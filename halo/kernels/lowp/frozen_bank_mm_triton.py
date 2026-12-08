"""Grouped GEMM over a frozen NVFP4/MXFP8 expert bank that decodes each weight tile in registers, so the bank is read
in its packed bytes and never materialized in bf16. Each tile decodes as ``from_pretrained`` dequantizes a release
(``(e2m1 * block scale) * global`` rounded once in fp32, then to bf16), so the product runs on the same bf16 weights
as a bf16 bank and differs from it only in fp32 accumulation order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.grouped_mm_triton import group_row_tile
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# The decode reads whole tiles along the packed axis: ``K`` must be a multiple of the widest tile.
BANK_MM_K_MULTIPLE = 128
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)
# fp32 bits of 0.5, the exponent a normal e2m1 code's two exponent bits are added to.
_HALF_BITS = tl.constexpr(126 << 23)

# Sized for SM120's ~99 KB of shared memory per block. One row tile per expert at short sequences decodes each weight
# once; the 128- and 256-row tiles of long ones decode it once per tile.
_BANK_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for bm, bn, bk, warps, stages in (
        (64, 64, 128, 4, 3),
        (64, 128, 64, 4, 3),
        (64, 128, 128, 4, 3),
        (64, 128, 128, 8, 3),
        (128, 128, 64, 8, 3),
        (128, 128, 128, 8, 2),
        (128, 256, 64, 8, 3),
        (256, 128, 64, 8, 3),
    )
]


@triton.jit
def _e2m1(code):
    """fp32 of each e2m1 code (bit 3 the sign), built from its bits: a normal code's exponent and mantissa land on
    fp32's above 0.5's exponent, and the subnormal code 1 is 0.5."""
    magnitude = code & 7
    bits = tl.where(magnitude >= 2, (magnitude << 22) + _HALF_BITS, (magnitude & 1) * _HALF_BITS)
    return (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)


# Four bytes per call, each converted by one ``cvt`` to the f16 pair of its codes, low nibble in the low half.
_E2M1X2_ASM = tl.constexpr(
    """
{
.reg .b8 b<4>;
.reg .b32 h<4>;
.reg .f16 lo<4>, hi<4>;
mov.b32 {b0, b1, b2, b3}, $8;
cvt.rn.f16x2.e2m1x2 h0, b0;
cvt.rn.f16x2.e2m1x2 h1, b1;
cvt.rn.f16x2.e2m1x2 h2, b2;
cvt.rn.f16x2.e2m1x2 h3, b3;
mov.b32 {lo0, hi0}, h0;
mov.b32 {lo1, hi1}, h1;
mov.b32 {lo2, hi2}, h2;
mov.b32 {lo3, hi3}, h3;
cvt.f32.f16 $0, lo0;
cvt.f32.f16 $1, lo1;
cvt.f32.f16 $2, lo2;
cvt.f32.f16 $3, lo3;
cvt.f32.f16 $4, hi0;
cvt.f32.f16 $5, hi1;
cvt.f32.f16 $6, hi2;
cvt.f32.f16 $7, hi3;
}
"""
)


@triton.jit
def _e2m1_pair(packed, HW_E2M1: tl.constexpr):
    """fp32 of each byte's low and high e2m1 code. ``HW_E2M1`` (SM100 and SM120) converts a byte's two codes in one
    instruction, a fraction of the integer work of building them from their bits."""
    if HW_E2M1:
        low, high = tl.inline_asm_elementwise(
            _E2M1X2_ASM, "=r,=r,=r,=r,=r,=r,=r,=r,r", [packed], dtype=(tl.float32, tl.float32), is_pure=True, pack=4
        )
    else:
        packed = packed.to(tl.int32)
        low, high = _e2m1(packed & 0x0F), _e2m1(packed >> 4)
    return low, high


@triton.jit
def _decode_tile(
    data_ptr, scales_ptr, global_ptr, group, rows, row_mask, col0, stride_de, stride_dn, stride_se, stride_sn,
    global_groups, rows_per_global, NVFP4: tl.constexpr, HW_E2M1: tl.constexpr, ROWS: tl.constexpr,
    COLS: tl.constexpr,
):  # fmt: skip
    """bf16 ``[ROWS, COLS]`` of expert ``group``'s weight rows ``rows`` (``[N, K]`` layout), columns
    ``[col0, col0 + COLS)``; masked rows read as zero."""
    data = data_ptr + group.to(tl.int64) * stride_de + rows.to(tl.int64)[:, None] * stride_dn
    scales = scales_ptr + group.to(tl.int64) * stride_se + rows.to(tl.int64)[:, None] * stride_sn
    if NVFP4:
        packed = tl.load(data + (col0 // 2 + tl.arange(0, COLS // 2))[None, :], mask=row_mask[:, None], other=0)
        low, high = _e2m1_pair(packed, HW_E2M1)
        values = tl.reshape(tl.join(low, high), [ROWS, COLS // 16, 16])
        block = tl.load(scales + (col0 // 16 + tl.arange(0, COLS // 16))[None, :], mask=row_mask[:, None], other=0.0)
        expert_scale = tl.load(global_ptr + group * global_groups + rows // rows_per_global, mask=row_mask, other=0.0)
        # e2m1 times e4m3 is exact in fp32; the global rounds it once, as the release's dequant does.
        weight = mul_rn(values * block.to(tl.float32)[:, :, None], expert_scale[:, None, None])
    else:
        values = tl.load(data + (col0 + tl.arange(0, COLS))[None, :], mask=row_mask[:, None], other=0.0)
        values = tl.reshape(values.to(tl.float32), [ROWS, COLS // 32, 32])
        codes = tl.load(scales + (col0 // 32 + tl.arange(0, COLS // 32))[None, :], mask=row_mask[:, None], other=0)
        codes = codes.to(tl.int32)
        block = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        weight = mul_rn(values, block[:, :, None])
    return tl.reshape(weight, [ROWS, COLS]).to(tl.bfloat16)


def _whole_block_configs(configs, named_args, **kwargs):
    """The configs whose tiles along the bank's ``K`` divide it, so no decode reads past a row's packed bytes."""
    args = {**named_args, **kwargs}
    k_tile, k = ("BLOCK_K", args["Q"]) if args["CONTRACT_K"] else ("BLOCK_N", args["P"])
    return [config for config in configs if k % config.kwargs[k_tile] == 0]


@triton.autotune(
    configs=_BANK_CONFIGS,
    key=["P", "Q", "ROWS_PER_GROUP", "NVFP4", "CONTRACT_K"],
    prune_configs_by={"early_config_prune": _whole_block_configs},
    cache_results=True,
)
@triton.jit
def _bank_rows_kernel(
    a_ptr, data_ptr, scales_ptr, global_ptr, out_ptr, offs_ptr, P, Q, ROWS_PER_GROUP,
    stride_am, stride_aq, stride_de, stride_dn, stride_se, stride_sn, global_groups, rows_per_global,
    stride_om, stride_op,
    NUM_GROUPS: tl.constexpr, GROUPS_POW2: tl.constexpr, NVFP4: tl.constexpr, HW_E2M1: tl.constexpr,
    CONTRACT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``out[rows of g] = a[rows of g] @ W[g].T`` (``CONTRACT_K``: contract the bank's ``K``, ``P = N``) or
    ``@ W[g]`` (contract its ``N``, ``P = K``), ``Q`` the contracted width. The column tiles of one row tile launch
    together, so its ``a`` rows stay in L2."""
    pid_p = tl.program_id(0)
    group, rows, row_mask = group_row_tile(offs_ptr, tl.program_id(1), NUM_GROUPS, GROUPS_POW2, BLOCK_M)
    if group >= NUM_GROUPS:
        return
    cols = pid_p * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < P
    ks = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rows.to(tl.int64)[:, None] * stride_am + ks[None, :] * stride_aq
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for q0 in range(0, Q, BLOCK_K):
        k_mask = ks < Q - q0
        a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        if CONTRACT_K:
            w = _decode_tile(
                data_ptr, scales_ptr, global_ptr, group, cols, col_mask, q0, stride_de, stride_dn, stride_se,
                stride_sn, global_groups, rows_per_global, NVFP4, HW_E2M1, BLOCK_N, BLOCK_K,
            )  # fmt: skip
            acc = tl.dot(a, tl.trans(w), acc)
        else:
            w = _decode_tile(
                data_ptr, scales_ptr, global_ptr, group, q0 + ks, k_mask, pid_p * BLOCK_N, stride_de, stride_dn,
                stride_se, stride_sn, global_groups, rows_per_global, NVFP4, HW_E2M1, BLOCK_K, BLOCK_N,
            )  # fmt: skip
            acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_aq
    out_ptrs = out_ptr + rows.to(tl.int64)[:, None] * stride_om + cols[None, :] * stride_op
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


def supports_bank_grouped_mm(data: torch.Tensor, in_features: int, out_features: int) -> bool:
    """Whether :func:`bank_grouped_mm` takes a bank of packed ``data``: on CUDA, with ``K`` and ``N`` multiples of
    :data:`BANK_MM_K_MULTIPLE`, so every tile of either GEMM direction decodes whole scale blocks."""
    return data.is_cuda and in_features % BANK_MM_K_MULTIPLE == 0 and out_features % BANK_MM_K_MULTIPLE == 0


def bank_grouped_mm(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    offs: torch.Tensor,
    *,
    contract_k: bool,
) -> torch.Tensor:
    """bf16 ``mat_a`` (rows stacked by expert, ``offs`` the int32 group ends) times each expert's bank weight ``W``
    (``[E, N, K]``: ``data`` ``[E, N, K/2]`` nibbles with fp32 ``global_scale`` ``[E]`` or ``[E, G]`` (NVFP4), or
    ``[E, N, K]`` e4m3 (MXFP8), ``scales`` one per block along ``K``): ``[T, K] @ W.T -> [T, N]`` with
    ``contract_k``, the forward, else ``[T, N] @ W -> [T, K]``, the input gradient. Rows past ``offs[-1]`` are left
    unwritten."""
    nvfp4 = data.dtype == torch.uint8
    num_experts, out_features = data.shape[:2]
    in_features = data.shape[2] * (2 if nvfp4 else 1)
    if not supports_bank_grouped_mm(data, in_features, out_features):
        raise ValueError(
            f"bank_grouped_mm takes a CUDA bank with K and N multiples of {BANK_MM_K_MULTIPLE}, got "
            f"[{out_features}, {in_features}] on {data.device}"
        )
    width, contracted = (out_features, in_features) if contract_k else (in_features, out_features)
    rows = mat_a.shape[0]
    if mat_a.shape[1] != contracted:
        raise ValueError(f"bank_grouped_mm contracts {contracted} columns, got mat_a {list(mat_a.shape)}")
    out = mat_a.new_empty(rows, width)
    if rows == 0:
        return out
    if nvfp4:
        global_scale = global_scale.reshape(num_experts, -1)
        global_groups = global_scale.shape[1]
    else:
        global_scale, global_groups = scales, 1
    _bank_rows_kernel[lambda meta: (triton.cdiv(width, meta["BLOCK_N"]), triton.cdiv(rows, meta["BLOCK_M"]) + num_experts)](
        mat_a, data, scales, global_scale, out, offs, width, contracted,
        triton.next_power_of_2(max(1, rows // num_experts)),
        *mat_a.stride(), data.stride(0), data.stride(1), scales.stride(0), scales.stride(1), global_groups,
        out_features // global_groups, *out.stride(),
        NUM_GROUPS=num_experts, GROUPS_POW2=triton.next_power_of_2(num_experts), NVFP4=nvfp4,
        HW_E2M1=nvfp4 and torch.cuda.get_device_capability(data.device)[0] >= 10, CONTRACT_K=contract_k,
    )  # fmt: skip
    return out
