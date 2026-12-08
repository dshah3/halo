"""MXFP8 x MXFP8 grouped GEMM on SM120's block-scaled FP8 tensor cores, for a frozen expert bank's input gradient: the
weight is an e4m3 copy of the bank laid out with its blocks of 32 along the gradient's contraction, made once at load,
and the incoming gradient rows quantize to e4m3 per 32 inside the GEMM, each block under the smallest power-of-two
(ue8m0) scale that keeps it within e4m3's 448. Triton lowers ``tl.dot_scaled`` there to ``mma.sync``'s
``kind::mxf8f6f4`` instruction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.grouped_mm_triton import group_row_tile

MXFP8_BLOCK = 32
# The MMA reads whole K tiles of 128.
MXFP8_MMA_K_MULTIPLE = 128
# fp32 mantissa bits of 448 (1.75 * 2^8), e4m3's largest finite value.
_E4M3_MAX_MANTISSA = tl.constexpr(0x600000)

# Sized for SM120's ~99 KB of shared memory per block; a K tile of 128 is one 256-byte row of bf16 gradient.
_MMA_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk, warps, stages in (
        (64, 128, 128, 4, 3),
        (128, 64, 128, 4, 3),
        (128, 128, 64, 4, 3),
        (128, 128, 64, 8, 3),
        (128, 128, 128, 8, 2),
        (128, 256, 64, 8, 3),
        (256, 128, 64, 8, 3),
        (128, 256, 128, 8, 2),
        (256, 128, 128, 8, 2),
    )
]


@triton.jit
def _quantize_blocks(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """``(e4m3 [ROWS, COLS], ue8m0 codes [ROWS, COLS / 32])`` of fp32 ``x``: each block of 32 divided by the smallest
    power of two that maps its largest magnitude to at most 448, then rounded to nearest even."""
    blocks = tl.reshape(x, [ROWS, COLS // 32, 32])
    amax = tl.max(tl.abs(blocks), axis=2)
    bits = amax.to(tl.int32, bitcast=True)
    # amax = m * 2^E fits 448 * 2^(E - 8) when m <= 1.75, else needs 2^(E - 7).
    code = ((bits >> 23) & 0xFF) - 8 + ((bits & 0x7FFFFF) > _E4M3_MAX_MANTISSA).to(tl.int32)
    code = tl.minimum(tl.maximum(code, 0), 254)
    inverse = ((254 - code) << 23).to(tl.float32, bitcast=True)
    data = (blocks * inverse[:, :, None]).to(tl.float8e4nv)
    return tl.reshape(data, [ROWS, COLS]), code.to(tl.uint8)


@triton.jit
def _quantize_rows_kernel(x_ptr, data_ptr, scales_ptr, rows, K, stride_xm, stride_dm, stride_sm,
                          BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):  # fmt: skip
    row_ids = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    k0 = tl.program_id(1) * BLOCK_K
    row_mask = row_ids < rows
    cols = k0 + tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + row_ids.to(tl.int64)[:, None] * stride_xm + cols[None, :], mask=row_mask[:, None], other=0.0)
    data, codes = _quantize_blocks(x.to(tl.float32), BLOCK_R, BLOCK_K)
    tl.store(data_ptr + row_ids.to(tl.int64)[:, None] * stride_dm + cols[None, :], data, mask=row_mask[:, None])
    blocks = k0 // 32 + tl.arange(0, BLOCK_K // 32)
    tl.store(scales_ptr + row_ids.to(tl.int64)[:, None] * stride_sm + blocks[None, :], codes, mask=row_mask[:, None])


def quantize_rows_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(data, scales)`` of ``x`` ``[R, K]`` as MXFP8 per row: ``[R, K]`` e4m3 and ``[R, K/32]`` uint8 ue8m0 codes,
    so ``x ~ data * 2^(code - 127)``. ``K`` must be a multiple of 128."""
    rows, k = x.shape
    if k % MXFP8_MMA_K_MULTIPLE:
        raise ValueError(f"quantize_rows_mxfp8 takes K a multiple of {MXFP8_MMA_K_MULTIPLE}, got {k}")
    x = x.contiguous()
    data = torch.empty(rows, k, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(rows, k // MXFP8_BLOCK, dtype=torch.uint8, device=x.device)
    if rows:
        block_r = 32
        _quantize_rows_kernel[(triton.cdiv(rows, block_r), k // MXFP8_MMA_K_MULTIPLE)](
            x, data, scales, rows, k, x.stride(0), data.stride(0), scales.stride(0),
            BLOCK_R=block_r, BLOCK_K=MXFP8_MMA_K_MULTIPLE, num_warps=4,
        )  # fmt: skip
    return data, scales


def _whole_k_configs(configs, named_args, **kwargs):
    """The configs whose ``BLOCK_K`` divides ``K``, so no tile reads past a row."""
    k = {**named_args, **kwargs}["K"]
    return [config for config in configs if k % config.kwargs["BLOCK_K"] == 0]


@triton.autotune(
    configs=_MMA_CONFIGS,
    key=["N", "K", "ROWS_PER_GROUP", "A_QUANTIZED"],
    prune_configs_by={"early_config_prune": _whole_k_configs},
    cache_results=True,
)
@triton.jit
def _mxfp8_rows_kernel(
    a_ptr, a_scales_ptr, w_ptr, w_scales_ptr, out_ptr, offs_ptr, N, K, ROWS_PER_GROUP,
    stride_am, stride_asm, stride_we, stride_wn, stride_wse, stride_wsn, stride_om, stride_on,
    NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr, A_QUANTIZED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``out[rows of g] = mx(a[rows of g]) @ dequant(W[g]).T``: ``a`` bf16, quantized per 32 along ``K`` as each tile
    loads, ``W`` e4m3 ``[E, N, K]`` with its ue8m0 scales along ``K``."""
    pid_n = tl.program_id(0)
    group, rows, row_mask = group_row_tile(offs_ptr, tl.program_id(1), NUM_GROUPS, GROUPS_POW2, BLOCK_M)
    if group >= NUM_GROUPS:
        return
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    ks = tl.arange(0, BLOCK_K)
    blocks = tl.arange(0, BLOCK_K // 32)
    a_ptrs = a_ptr + rows.to(tl.int64)[:, None] * stride_am + ks[None, :]
    a_scale_ptrs = a_scales_ptr + rows.to(tl.int64)[:, None] * stride_asm + blocks[None, :]
    expert = group.to(tl.int64)
    w_ptrs = w_ptr + expert * stride_we + cols.to(tl.int64)[:, None] * stride_wn + ks[None, :]
    w_scale_ptrs = w_scales_ptr + expert * stride_wse + cols.to(tl.int64)[:, None] * stride_wsn + blocks[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        if A_QUANTIZED:
            a_data = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
            a_scale = tl.load(a_scale_ptrs, mask=row_mask[:, None], other=0)
        else:
            a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
            a_data, a_scale = _quantize_blocks(a, BLOCK_M, BLOCK_K)
        w = tl.load(w_ptrs, mask=col_mask[:, None], other=0.0)
        w_scale = tl.load(w_scale_ptrs, mask=col_mask[:, None], other=0)
        acc = tl.dot_scaled(a_data, a_scale, "e4m3", tl.trans(w), w_scale, "e4m3", acc)
        a_ptrs += BLOCK_K
        a_scale_ptrs += BLOCK_K // 32
        w_ptrs += BLOCK_K
        w_scale_ptrs += BLOCK_K // 32
    out_ptrs = out_ptr + rows.to(tl.int64)[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


def supports_mxfp8_mma(device: torch.device, contracted: int) -> bool:
    """Whether :func:`mxfp8_grouped_mm` runs on ``device`` over a contraction of ``contracted``: an SM120 GPU, whose
    ``mma.sync`` has the block-scaled FP8 kind, with the contraction a multiple of :data:`MXFP8_MMA_K_MULTIPLE`."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 12
        and contracted % MXFP8_MMA_K_MULTIPLE == 0
    )


def mxfp8_grouped_mm(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    offs: torch.Tensor,
    a_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 ``mat_a`` ``[T, K]`` (rows stacked by expert, ``offs`` the int32 group ends), quantized per 32 to MXFP8,
    times each expert's MXFP8 weight transposed (e4m3 ``data`` ``[E, N, K]``, ue8m0 ``scales`` ``[E, N, K/32]``):
    ``[T, N]`` bf16. Rows past ``offs[-1]`` are left unwritten."""
    num_experts, n, k = data.shape
    rows = mat_a.shape[0]
    if mat_a.shape[1] != k:
        raise ValueError(f"mxfp8_grouped_mm contracts {k} columns, got mat_a {list(mat_a.shape)}")
    quantized = a_scales is not None
    out = torch.empty(rows, n, dtype=torch.bfloat16 if quantized else mat_a.dtype, device=mat_a.device)
    if rows == 0:
        return out
    mat_a = mat_a.contiguous()
    a_scales = a_scales if quantized else mat_a
    _mxfp8_rows_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), triton.cdiv(rows, meta["BLOCK_M"]) + num_experts)](
        mat_a, a_scales, data, scales, out, offs, n, k, triton.next_power_of_2(max(1, rows // num_experts)),
        mat_a.stride(0), a_scales.stride(0), data.stride(0), data.stride(1), scales.stride(0), scales.stride(1), *out.stride(),
        NUM_GROUPS=num_experts, GROUPS_POW2=triton.next_power_of_2(num_experts), A_QUANTIZED=quantized,
    )  # fmt: skip
    return out
