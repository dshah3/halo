"""Triton grouped GEMM with ``F.grouped_mm``'s ``offs`` contract, for GPUs where torch has no native grouped kernel.
bf16/fp16 operands of any strides, fp32 accumulation, one launch per call: each program finds its group from the
device-side ``offs`` prefix, so nothing reads back to the host."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

TRITON_GROUPED_MM_DTYPES = (torch.bfloat16, torch.float16)

# Sized for SM120's ~99 KB of shared memory per block; a config over it is pruned by the autotuner as out of resources.
# Small tiles suit the few rows per expert of short sequences, 128x256 and 256x128 the long ones.
_ROW_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk, warps, stages in (
        (64, 64, 64, 4, 4),
        (64, 128, 64, 4, 3),
        (128, 128, 32, 4, 4),
        (128, 128, 64, 8, 3),
        (128, 256, 32, 8, 3),
        (256, 128, 32, 8, 3),
        (128, 256, 64, 8, 2),
    )
]
_CONTRACTION_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk, warps, stages in ((64, 128, 64, 4, 3), (128, 64, 64, 4, 3), (128, 128, 32, 8, 3))
]


def _set_tma_block_shapes(nargs: dict) -> None:
    """Autotune pre-hook: size the host descriptors' boxes to the config's tile."""
    bm, bn, bk = nargs["BLOCK_M"], nargs["BLOCK_N"], nargs["BLOCK_K"]
    nargs["a_desc"].block_shape = [bm, bk]
    nargs["b_desc"].block_shape = [1, bn, bk] if nargs["B_K_CONTIGUOUS"] else [1, bk, bn]


# Without per-element addresses in registers, 128x128x32 over four warps leads from 256 rows per group up.
_TMA_ROW_CONFIGS = [
    triton.Config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
        num_warps=warps,
        num_stages=stages,
        pre_hook=_set_tma_block_shapes,
    )
    for bm, bn, bk, warps, stages in (
        (64, 64, 64, 4, 4),
        (64, 128, 64, 4, 3),
        (128, 128, 32, 4, 4),
        (128, 128, 64, 8, 3),
        (128, 256, 32, 8, 4),
        (256, 128, 32, 8, 4),
    )
]


@triton.jit
def group_row_tile(offs_ptr, pid_m, NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr, BLOCK_M: tl.constexpr):
    """``(group, rows, row_mask)`` of the ``pid_m``-th row tile in group order, found from the device-side ``offs``
    group ends; ``group == NUM_GROUPS`` past the last tile (the grid holds one spare tile per group)."""
    groups = tl.arange(0, GROUPS_POW2)
    live = groups < NUM_GROUPS
    ends = tl.load(offs_ptr + groups, mask=live, other=0)
    starts = tl.load(offs_ptr + groups - 1, mask=live & (groups > 0), other=0)
    tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
    tile_ends = tl.cumsum(tiles, 0)
    group = tl.sum((tile_ends <= pid_m).to(tl.int32), 0)
    picked = groups == group
    row_end = tl.sum(tl.where(picked, ends, 0), 0)
    first_tile = tl.sum(tl.where(picked, tile_ends - tiles, 0), 0)
    rows = tl.sum(tl.where(picked, starts, 0), 0) + (pid_m - first_tile) * BLOCK_M + tl.arange(0, BLOCK_M)
    return group, rows, rows < row_end


@triton.autotune(configs=_ROW_CONFIGS, key=["N", "K", "ROWS_PER_GROUP", "stride_bn"], cache_results=True)
@triton.jit
def _grouped_rows_kernel(
    a_ptr, b_ptr, out_ptr, offs_ptr, N, K, ROWS_PER_GROUP,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_om, stride_on,
    NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``out[rows of g] = a[rows of g] @ b[g]``. Program ``pid_m`` takes the ``pid_m``-th row tile in group order; the
    column tiles of one row tile launch together, so its ``a`` rows stay in L2 rather than streaming once per column."""
    pid_n = tl.program_id(0)
    group, rows, row_mask = group_row_tile(offs_ptr, tl.program_id(1), NUM_GROUPS, GROUPS_POW2, BLOCK_M)
    if group >= NUM_GROUPS:
        return
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    ks = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rows.to(tl.int64)[:, None] * stride_am + ks[None, :] * stride_ak
    b_ptrs = b_ptr + group.to(tl.int64) * stride_be + ks[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = ks < K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    out_ptrs = out_ptr + rows.to(tl.int64)[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


@triton.autotune(configs=_TMA_ROW_CONFIGS, key=["N", "K", "ROWS_PER_GROUP", "B_K_CONTIGUOUS"], cache_results=True)
@triton.jit
def _grouped_rows_tma_kernel(
    a_desc, b_desc, out_ptr, offs_ptr, N, K, ROWS_PER_GROUP, stride_om, stride_on,
    NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr, B_K_CONTIGUOUS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """:func:`_grouped_rows_kernel` with both operands read by TMA. A row tile may run past its group into the next
    group's rows (or past ``a``, zero-filled); those rows are computed but never stored. ``B_K_CONTIGUOUS`` reads a
    weight stored ``[G, N, K]`` (the input gradient's transposed view) through its untransposed descriptor."""
    pid_n = tl.program_id(0)
    group, rows, row_mask = group_row_tile(offs_ptr, tl.program_id(1), NUM_GROUPS, GROUPS_POW2, BLOCK_M)
    if group >= NUM_GROUPS:
        return
    row0 = tl.min(rows, 0)
    col0 = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = a_desc.load([row0, k * BLOCK_K])
        if B_K_CONTIGUOUS:
            b = b_desc.load([group, col0, k * BLOCK_K]).reshape(BLOCK_N, BLOCK_K).T
        else:
            b = b_desc.load([group, k * BLOCK_K, col0]).reshape(BLOCK_K, BLOCK_N)
        acc = tl.dot(a, b, acc)
    cols = col0 + tl.arange(0, BLOCK_N)
    out_ptrs = out_ptr + rows.to(tl.int64)[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & (cols < N)[None, :])


@triton.autotune(configs=_CONTRACTION_CONFIGS, key=["M", "N", "ROWS_PER_GROUP"], cache_results=True)
@triton.jit
def _grouped_contraction_kernel(
    a_ptr, b_ptr, out_ptr, offs_ptr, M, N, ROWS_PER_GROUP,
    stride_am, stride_at, stride_bt, stride_bn, stride_oe, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``out[g] = a[:, span of g] @ b[span of g]``; an empty span stores zeros."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    group = tl.program_id(2)
    end = tl.load(offs_ptr + group)
    start = tl.where(group > 0, tl.load(offs_ptr + tl.maximum(group - 1, 0)), 0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for t in range(start, end, BLOCK_K):
        span = (t + ks).to(tl.int64)
        t_mask = span < end
        a = tl.load(
            a_ptr + rows[:, None] * stride_am + span[None, :] * stride_at,
            mask=(rows < M)[:, None] & t_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + span[:, None] * stride_bt + cols[None, :] * stride_bn,
            mask=t_mask[:, None] & (cols < N)[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    out_ptrs = out_ptr + group.to(tl.int64) * stride_oe + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(rows < M)[:, None] & (cols < N)[None, :])


def _is_tma_operand(t: torch.Tensor) -> bool:
    """Whether a TMA descriptor can address ``t``: an SM90+ device, unit last stride, 16-byte aligned base and outer
    strides."""
    return (
        torch.cuda.get_device_capability(t.device)[0] >= 9
        and t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(stride * t.element_size() % 16 == 0 for stride in t.stride()[:-1])
    )


def triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` for its two ragged forms: ``[T, K] x [G, K, N] -> [T, N]`` with
    ``offs`` ending each group's rows (rows past ``offs[-1]`` are left unwritten, as torch leaves them), and
    ``[M, T] x [T, N] -> [G, M, N]`` with ``offs`` ending each group's span of the contraction. ``offs`` is int32."""
    groups = offs.numel()
    if mat_b.dim() == 3:
        rows, k = mat_a.shape
        n = mat_b.shape[-1]
        out = mat_a.new_empty(rows, n)
        if out.numel() == 0:
            return out
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), triton.cdiv(rows, meta["BLOCK_M"]) + groups)  # noqa: E731
        rows_per_group = triton.next_power_of_2(max(1, rows // groups))
        groups_pow2 = triton.next_power_of_2(groups)
        b_k_contiguous = mat_b.stride(-2) == 1 and mat_b.stride(-1) != 1
        b_stored = mat_b.transpose(-2, -1) if b_k_contiguous else mat_b
        if _is_tma_operand(mat_a) and _is_tma_operand(b_stored):
            # Encoding a descriptor needs a current driver context, which a thread that has run no CUDA call yet (the
            # autograd engine's, at its first backward op) lacks; cudaSetDevice makes the primary one current.
            torch.cuda.set_device(mat_a.device)
            # Boxes are placeholders until the autotune pre-hook sizes them to the config.
            a_desc = TensorDescriptor.from_tensor(mat_a, [1, 1])
            b_desc = TensorDescriptor.from_tensor(b_stored, [1, 1, 1])
            _grouped_rows_tma_kernel[grid](
                a_desc, b_desc, out, offs, n, k, rows_per_group, *out.stride(),
                NUM_GROUPS=groups, GROUPS_POW2=groups_pow2, B_K_CONTIGUOUS=b_k_contiguous,
            )  # fmt: skip
            return out
        _grouped_rows_kernel[grid](
            mat_a, mat_b, out, offs, n, k, rows_per_group,
            *mat_a.stride(), *mat_b.stride(), *out.stride(),
            NUM_GROUPS=groups, GROUPS_POW2=groups_pow2,
        )  # fmt: skip
        return out
    m, span = mat_a.shape
    n = mat_b.shape[-1]
    out = mat_a.new_empty(groups, m, n)
    if out.numel() == 0:
        return out
    _grouped_contraction_kernel[lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"]), groups)](
        mat_a, mat_b, out, offs, m, n, triton.next_power_of_2(max(1, span // groups)),
        *mat_a.stride(), *mat_b.stride(), *out.stride(),
    )  # fmt: skip
    return out
