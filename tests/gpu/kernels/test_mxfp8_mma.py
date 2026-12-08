#!/usr/bin/env python
"""The MXFP8 grouped GEMM on SM120's FP8 tensor cores (``mxfp8_grouped_mm``) and a frozen bank's input gradient on it:
the row quantize gives OCP MX's e4m3 codes under the smallest power-of-two scale that fits each block of 32 in 448, the
GEMM equals an fp32 matmul of the two dequantized operands with experts routed nothing and quantizes the same in the
GEMM as beforehand, and a bank holding an input-gradient copy runs its backward on it, near the bf16 bank's.

Collected by pytest as well as launched by the manifest, so a ``--mode test`` selector runs it in one process."""

import torch

from halo.kernels.lowp.frozen_bank import (
    FrozenExpertBank,
    build_mxfp8_input_grad_weight,
    frozen_bank_grouped_mm,
)
from halo.kernels.lowp.mxfp8_mma_triton import mxfp8_grouped_mm, quantize_rows_mxfp8
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# (N, K) of a bank: the input gradient contracts N, a multiple of 128 but not 256 in the second.
SHAPES = ((512, 384), (384, 256))
# Rows per expert, zero for an expert routed nothing, the first and last included.
COUNTS = (0, 37, 0, 130, 1, 64, 200, 0)


def _offs() -> torch.Tensor:
    return torch.tensor(COUNTS, device=DEV).cumsum(0).to(torch.int32)


def _spread(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """bf16 rows with per-channel and per-row magnitudes spread over orders of magnitude."""
    channel = torch.exp(2 * torch.randn(cols, device=DEV, generator=generator))
    row = torch.exp(2 * torch.randn(rows, 1, device=DEV, generator=generator))
    return (torch.randn((rows, cols), device=DEV, generator=generator) * channel * row * 1e-4).bfloat16()


def _reference_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(e4m3, ue8m0)`` of ``x`` per 32: the scale exponent is ``ceil(log2(amax / 448))``."""
    blocks = x.float().view(x.shape[0], -1, 32)
    amax = blocks.abs().amax(-1)
    exponent = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127))
    data = (blocks / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn)
    return data.view(x.shape), (exponent + 127).to(torch.uint8)


def _dequantize(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    blocks = data.float().view(*data.shape[:-1], -1, 32)
    return (blocks * torch.exp2(scales.float() - 127)[..., None]).view(data.shape)


def _bank(n: int, k: int, generator: torch.Generator) -> FrozenExpertBank:
    experts = len(COUNTS)
    data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
    scales = (torch.rand((experts, n, k // 16), device=DEV, generator=generator) * 448).to(torch.float8_e4m3fn)
    global_scale = torch.rand((experts,), device=DEV, generator=generator) * 1e-2 + 1e-4
    bank = FrozenExpertBank("nvfp4", data, scales, global_scale, quantizes_activations=True)
    grad_data, grad_scales = build_mxfp8_input_grad_weight(bank)
    return FrozenExpertBank(
        "nvfp4", data, scales, global_scale, True, input_grad_data=grad_data, input_grad_scales=grad_scales
    )


def check_quantize_is_mx() -> None:
    """Codes and scales equal the OCP MX reference exactly, a block whose amax sits just above 1.75 * 2^e included, and
    an all-zero row quantizes to zeros."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    x = _spread(1024, 384, generator)
    x[0, :32] = torch.tensor(1.796875, dtype=torch.bfloat16)  # mantissa above 448's: the scale steps up
    x[1, :32] = torch.tensor(1.75, dtype=torch.bfloat16)  # exactly 448's: it does not
    x[2] = 0
    data, scales = quantize_rows_mxfp8(x)
    want_data, want_scales = _reference_mxfp8(x)
    assert torch.equal(scales, want_scales), "ue8m0 scales differ from the MX reference"
    assert torch.equal(data.view(torch.uint8), want_data.view(torch.uint8)), "e4m3 codes differ from the MX reference"
    assert data[2].float().abs().sum() == 0
    error = ((_dequantize(data, scales) - x.float()).norm() / x.float().norm()).item()
    assert error < 0.05, f"quantize relative error {error:.2e}"
    log(f"  quantize: exact against the MX reference, relative error {error:.1e}")


def check_matches_dequantized_matmul() -> None:
    """The output equals an fp32 matmul of the dequantized operands, to the bf16 output's rounding, whether the GEMM
    quantizes the rows as it loads them or takes them quantized."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    for n, k in SHAPES:
        a = _spread(sum(COUNTS), k, generator)
        w_data, w_scales = quantize_rows_mxfp8(_spread(len(COUNTS) * n, k, generator))
        w_data, w_scales = w_data.view(len(COUNTS), n, k), w_scales.view(len(COUNTS), n, k // 32)
        a_data, a_scales = quantize_rows_mxfp8(a)
        activation, weight = _dequantize(a_data, a_scales), _dequantize(w_data, w_scales)
        expected = torch.cat([rows @ w.t() for rows, w in zip(activation.split(list(COUNTS)), weight, strict=True)])
        out = mxfp8_grouped_mm(a, w_data, w_scales, _offs())
        prequantized = mxfp8_grouped_mm(a_data, w_data, w_scales, _offs(), a_scales=a_scales)
        assert torch.equal(out, prequantized), f"[{n}, {k}]: quantizing in the GEMM differs from beforehand"
        error = ((out.float() - expected).norm() / expected.norm()).item()
        assert error < 4e-3, f"[{n}, {k}]: relative error {error:.2e} against the dequantized matmul"
        log(f"  [{n}, {k}]: relative error {error:.1e} against the dequantized matmul")


def check_bank_input_grad() -> None:
    """A bank holding an input-gradient copy runs its backward on it: the copy dequantizes near the bf16 weight, and the
    gradient is the MXFP8 GEMM's, a few percent from the bf16 bank's."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    for n, k in SHAPES:
        bank = _bank(n, k, generator)
        weight = bank.dequantize_linear().float()
        copy = _dequantize(bank.input_grad_data, bank.input_grad_scales)
        weight_error = ((copy - weight.transpose(1, 2)).norm() / weight.norm()).item()
        assert weight_error < 0.04, f"[{n}, {k}]: input-gradient copy relative error {weight_error:.2e}"
        x = _spread(sum(COUNTS), k, generator).requires_grad_(True)
        grad = _spread(sum(COUNTS), n, generator)
        frozen_bank_grouped_mm(x, bank, offs=_offs()).backward(grad)
        assert torch.equal(x.grad, mxfp8_grouped_mm(grad, bank.input_grad_data, bank.input_grad_scales, _offs()))
        expected = torch.cat([g.float() @ w for g, w in zip(grad.split(list(COUNTS)), weight, strict=True)])
        error = ((x.grad.float() - expected).norm() / expected.norm()).item()
        assert error < 0.06, f"[{n}, {k}]: input gradient relative error {error:.2e} against the bf16 bank's"
        log(f"  [{n}, {k}]: copy error {weight_error:.1e}, input gradient error {error:.1e} against bf16")


def test_quantize_is_mx():
    check_quantize_is_mx()


def test_matches_dequantized_matmul():
    check_matches_dequantized_matmul()


def test_bank_input_grad():
    check_bank_input_grad()


@gpu_test_main(exact_world_size=1, prefix="mxfp8_mma", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "quantize_is_mx", check_quantize_is_mx)
    record_check(checks, "matches_dequantized_matmul", check_matches_dequantized_matmul)
    record_check(checks, "bank_input_grad", check_bank_input_grad)
    return {"checks": checks}


if __name__ == "__main__":
    run()
