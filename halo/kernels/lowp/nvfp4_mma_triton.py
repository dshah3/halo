"""NVFP4 x NVFP4 grouped GEMM on SM120's block-scaled FP4 tensor cores, for a frozen NVFP4 expert bank's forward: the
weight is the bank's packed bytes as the release stores them, the activation rows are quantized to NVFP4 the way the
release declares for those layers (per-row amax, an e4m3 scale per 16, round to nearest, each block scaled to 6 or to
4, whichever reconstructs it with less absolute error). Triton lowers ``tl.dot_scaled`` there to ``mma.sync``'s
``kind::mxf4nvf4`` instruction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.grouped_mm_triton import group_row_tile

NVFP4_BLOCK = 16
# The MMA reads whole K tiles of 128.
NVFP4_MMA_K_MULTIPLE = 128
# Four Over Six's e4m3 ceiling for a block scale: a block scaled to 4 takes 1.5x the scale of one scaled to 6.
_SCALE_CEILING = tl.constexpr(256.0)
_E2M1_MAX = tl.constexpr(6.0)

# Sized for SM120's ~99 KB of shared memory per block; a K tile of 128 is one 64-byte row of packed bytes.
_MMA_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk, warps, stages in (
        (64, 128, 128, 4, 3),
        (128, 128, 128, 4, 3),
        (128, 128, 128, 8, 3),
        (128, 128, 256, 8, 2),
        (128, 256, 128, 8, 3),
        (256, 128, 128, 8, 3),
    )
]


@triton.jit
def _e2m1_code(scaled):
    """Round-to-nearest-even e2m1 code of each fp32 (bit 3 the sign), saturating at 6."""
    mag = tl.abs(scaled)
    code = (
        (mag > 0.25).to(tl.int32)
        + (mag >= 0.75).to(tl.int32)
        + (mag > 1.25).to(tl.int32)
        + (mag >= 1.75).to(tl.int32)
        + (mag > 2.5).to(tl.int32)
        + (mag >= 3.5).to(tl.int32)
        + (mag > 5.0).to(tl.int32)
    )
    return code | tl.where(scaled < 0, 8, 0)


@triton.jit
def _e2m1_magnitude(code):
    """The magnitude an e2m1 code's low three bits encode."""
    m = (code & 7).to(tl.float32)
    return tl.where(m < 4, m * 0.5, tl.where(m < 6, m - 2.0, 2.0 * m - 8.0))


@triton.jit
def _quantize_block(x, amax, ceiling: tl.constexpr):
    """``(codes, e4m3 scale, absolute error per block)`` of fp32 ``x`` ``[R, B, 16]`` with each block's largest value
    mapped to ``ceiling`` against a decode scale of ``amax / (6 * 256)`` per row."""
    encode = tl.where(amax > 0, _E2M1_MAX * _SCALE_CEILING / amax, 0.0)
    block_max = tl.max(tl.abs(x), axis=2)
    scale = (block_max / ceiling * encode[:, None]).to(tl.float8e4nv)
    scale32 = scale.to(tl.float32)
    inverse = tl.where(scale32 > 0, encode[:, None] / scale32, 0.0)
    codes = _e2m1_code(x * inverse[:, :, None])
    decoded = tl.where((codes & 8) != 0, -1.0, 1.0) * _e2m1_magnitude(codes)
    step = scale32 / tl.where(encode > 0, encode, 1.0)[:, None]
    error = tl.sum(tl.abs(decoded * step[:, :, None] - x), axis=2)
    return codes, scale, error


@triton.jit
def _quantize_rows_kernel(
    x_ptr, data_ptr, scales_ptr, global_ptr, rows, K, stride_xm, stride_dm, stride_sm,
    BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    row_ids = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = row_ids < rows
    x_rows = x_ptr + row_ids.to(tl.int64)[:, None] * stride_xm
    cols = tl.arange(0, BLOCK_K)
    amax = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_rows + (k0 + cols)[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    blocks = tl.arange(0, BLOCK_K // 16)
    pairs = tl.arange(0, BLOCK_K // 2)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_rows + (k0 + cols)[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
        x = tl.reshape(x, [BLOCK_R, BLOCK_K // 16, 16])
        codes6, scale6, error6 = _quantize_block(x, amax, 6.0)
        codes4, scale4, error4 = _quantize_block(x, amax, 4.0)
        four = error4 < error6
        codes = tl.reshape(tl.where(four[:, :, None], codes4, codes6), [BLOCK_R, BLOCK_K // 2, 2])
        low, high = tl.split(codes)
        tl.store(
            data_ptr + row_ids.to(tl.int64)[:, None] * stride_dm + (k0 // 2 + pairs)[None, :],
            (low | (high << 4)).to(tl.uint8),
            mask=row_mask[:, None],
        )
        tl.store(
            scales_ptr + row_ids.to(tl.int64)[:, None] * stride_sm + (k0 // 16 + blocks)[None, :],
            tl.where(four, scale4, scale6),
            mask=row_mask[:, None],
        )
    tl.store(global_ptr + row_ids, amax / (_E2M1_MAX * _SCALE_CEILING), mask=row_mask)


def quantize_rows_nvfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(data, scales, global_scale)`` of bf16 ``x`` ``[T, K]`` as NVFP4 per row: ``[T, K/2]`` uint8 nibbles (the
    lower first), ``[T, K/16]`` e4m3 block scales and an fp32 decode scale per row, so ``x ~ e2m1 * scale * global``.
    ``K`` must be a multiple of 64."""
    rows, k = x.shape
    if k % 64:
        raise ValueError(f"quantize_rows_nvfp4 takes K a multiple of 64, got {k}")
    data = torch.empty(rows, k // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(rows, k // NVFP4_BLOCK, dtype=torch.float8_e4m3fn, device=x.device)
    global_scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        block_r = 16
        _quantize_rows_kernel[(triton.cdiv(rows, block_r),)](
            x, data, scales, global_scale, rows, k, x.stride(0), data.stride(0), scales.stride(0),
            BLOCK_R=block_r, BLOCK_K=64, num_warps=4,
        )  # fmt: skip
    return data, scales, global_scale


def _whole_k_configs(configs, named_args, **kwargs):
    """The configs whose ``BLOCK_K`` divides ``K``, so no tile reads past a row's packed bytes."""
    k = {**named_args, **kwargs}["K"]
    return [config for config in configs if k % config.kwargs["BLOCK_K"] == 0]


@triton.autotune(
    configs=_MMA_CONFIGS,
    key=["N", "K", "ROWS_PER_GROUP"],
    prune_configs_by={"early_config_prune": _whole_k_configs},
    cache_results=True,
)
@triton.jit
def _nvfp4_rows_kernel(
    a_ptr, a_scales_ptr, a_global_ptr, w_ptr, w_scales_ptr, w_global_ptr, out_ptr, offs_ptr, N, K, ROWS_PER_GROUP,
    stride_am, stride_asm, stride_we, stride_wn, stride_wse, stride_wsn, global_groups, rows_per_global,
    stride_om, stride_on,
    NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``out[rows of g] = dequant(a[rows of g]) @ dequant(W[g]).T``, both operands NVFP4 with their block scales along
    ``K``; the two fp32 global scales multiply the fp32 accumulator once."""
    pid_n = tl.program_id(0)
    group, rows, row_mask = group_row_tile(offs_ptr, tl.program_id(1), NUM_GROUPS, GROUPS_POW2, BLOCK_M)
    if group >= NUM_GROUPS:
        return
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    packed = tl.arange(0, BLOCK_K // 2)
    blocks = tl.arange(0, BLOCK_K // 16)
    a_ptrs = a_ptr + rows.to(tl.int64)[:, None] * stride_am + packed[None, :]
    a_scale_ptrs = a_scales_ptr + rows.to(tl.int64)[:, None] * stride_asm + blocks[None, :]
    expert = group.to(tl.int64)
    w_ptrs = w_ptr + expert * stride_we + cols.to(tl.int64)[:, None] * stride_wn + packed[None, :]
    w_scale_ptrs = w_scales_ptr + expert * stride_wse + cols.to(tl.int64)[:, None] * stride_wsn + blocks[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=row_mask[:, None], other=0)
        a_scale = tl.load(a_scale_ptrs, mask=row_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=col_mask[:, None], other=0)
        w_scale = tl.load(w_scale_ptrs, mask=col_mask[:, None], other=0.0)
        acc = tl.dot_scaled(a, a_scale, "e2m1", tl.trans(w), w_scale, "e2m1", acc)
        a_ptrs += BLOCK_K // 2
        a_scale_ptrs += BLOCK_K // 16
        w_ptrs += BLOCK_K // 2
        w_scale_ptrs += BLOCK_K // 16
    a_global = tl.load(a_global_ptr + rows, mask=row_mask, other=0.0)
    w_global = tl.load(w_global_ptr + group * global_groups + cols // rows_per_global, mask=col_mask, other=0.0)
    acc = acc * a_global[:, None] * w_global[None, :]
    out_ptrs = out_ptr + rows.to(tl.int64)[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


def supports_nvfp4_mma(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`nvfp4_grouped_mm` takes a bank of packed ``data``: on an SM120 GPU, whose ``mma.sync`` has the
    block-scaled FP4 kind, with ``K`` a multiple of :data:`NVFP4_MMA_K_MULTIPLE`."""
    return (
        data.is_cuda
        and data.dtype == torch.uint8
        and torch.cuda.get_device_capability(data.device)[0] == 12
        and in_features % NVFP4_MMA_K_MULTIPLE == 0
    )


def nvfp4_grouped_mm(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """bf16 ``mat_a`` ``[T, K]`` (rows stacked by expert, ``offs`` the int32 group ends), quantized per row to NVFP4,
    times each expert's NVFP4 bank weight transposed (``data`` ``[E, N, K/2]``, e4m3 ``scales`` ``[E, N, K/16]``,
    fp32 ``global_scale`` ``[E]`` or ``[E, G]`` over ``G`` equal row groups): ``[T, N]`` bf16. Rows past ``offs[-1]``
    are left unwritten."""
    num_experts, n = data.shape[:2]
    k = data.shape[2] * 2
    rows = mat_a.shape[0]
    if mat_a.shape[1] != k:
        raise ValueError(f"nvfp4_grouped_mm contracts {k} columns, got mat_a {list(mat_a.shape)}")
    out = mat_a.new_empty(rows, n)
    if rows == 0:
        return out
    a_data, a_scales, a_global = quantize_rows_nvfp4(mat_a)
    global_scale = global_scale.reshape(num_experts, -1)
    groups = global_scale.shape[1]
    _nvfp4_rows_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), triton.cdiv(rows, meta["BLOCK_M"]) + num_experts)](
        a_data, a_scales, a_global, data, scales, global_scale, out, offs, n, k,
        triton.next_power_of_2(max(1, rows // num_experts)),
        a_data.stride(0), a_scales.stride(0), data.stride(0), data.stride(1), scales.stride(0), scales.stride(1),
        groups, n // groups, *out.stride(),
        NUM_GROUPS=num_experts, GROUPS_POW2=triton.next_power_of_2(num_experts),
    )  # fmt: skip
    return out
