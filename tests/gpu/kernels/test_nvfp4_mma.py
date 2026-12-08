#!/usr/bin/env python
"""The W4A4 NVFP4 grouped GEMM on SM120's FP4 tensor cores (``nvfp4_grouped_mm``): its activation quantize gives
Four Over Six's codes and scales (per-row amax, e4m3 per 16, round to nearest, the block scaled to 6 or 4 by absolute
error), the GEMM equals an fp32 matmul of the two dequantized operands with experts routed nothing, an NVFP4 global per
gate/up half and ``K`` a multiple of 128 only, and a bank that quantizes its activations runs it in forward and returns
the bf16 bank's input gradient.

Collected by pytest as well as launched by the manifest, so a ``--mode test`` selector runs it in one process."""

import torch

from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from halo.kernels.lowp.nvfp4_mma_triton import nvfp4_grouped_mm, quantize_rows_nvfp4
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# (N, K): a gate/up and a down at K a multiple of 128 only.
SHAPES = ((512, 384), (384, 256))
# Rows per expert, zero for an expert routed nothing, the first and last included.
COUNTS = (0, 37, 0, 130, 1, 64, 200, 0)


def _decode(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 ``[..., K]`` of ``[..., K/2]`` nibbles (the lower first) times their e4m3 scale per 16."""
    lut = torch.tensor(E2M1, device=DEV)
    values = torch.stack((lut[(data & 0x0F).long()], lut[(data >> 4).long()]), dim=-1)
    values = values.reshape(*data.shape[:-1], -1, 16) * scales.float()[..., None]
    return values.flatten(-2)


def _four_over_six(x: torch.Tensor) -> torch.Tensor:
    """Four Over Six's fake-quantized fp32 ``x``, per its reference: decode scale ``amax / (6 * 256)``."""
    blocks = x.float().view(x.shape[0], -1, 16)
    encode = 1536.0 / x.float().abs().amax(1)[:, None]
    block_max = blocks.abs().amax(-1)
    best, best_error = None, None
    for ceiling in (6.0, 4.0):
        scale = (block_max / ceiling * encode).to(torch.float8_e4m3fn).float()
        scaled = (blocks * (encode / scale)[..., None]).abs()
        rounded = torch.where(
            scaled < 2,
            torch.round(2 * scaled) / 2,
            torch.where(scaled < 4, torch.round(scaled), 2 * torch.round(scaled / 2)),
        )
        decoded = rounded.clamp(max=6) * blocks.sign() * (scale / encode)[..., None]
        error = (decoded - blocks).abs().sum(-1)
        if best is None:
            best, best_error = decoded, error
        else:
            best = torch.where((error < best_error)[..., None], decoded, best)
            best_error = torch.minimum(error, best_error)
    return best.view(x.shape)


def _bank(n: int, k: int, generator: torch.Generator, groups: int = 1) -> FrozenExpertBank:
    experts = len(COUNTS)
    data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
    scales = (torch.rand((experts, n, k // 16), device=DEV, generator=generator) * 448).to(torch.float8_e4m3fn)
    global_scale = torch.rand((experts, groups), device=DEV, generator=generator) * 1e-2 + 1e-4
    return FrozenExpertBank(
        "nvfp4", data, scales, global_scale.squeeze(1) if groups == 1 else global_scale, quantizes_activations=True
    )


def _banks():
    generator = torch.Generator(device=DEV).manual_seed(0)
    for n, k in SHAPES:
        yield f"[{n}, {k}]", _bank(n, k, generator)
    yield "[512, 384] per-half global", _bank(512, 384, generator, groups=2)


def _offs(counts=COUNTS) -> torch.Tensor:
    return torch.tensor(counts, device=DEV).cumsum(0).to(torch.int32)


def _activations(rows: int, k: int, generator: torch.Generator) -> torch.Tensor:
    """Rows with per-channel magnitudes spread over orders of magnitude, so blocks pick both ceilings."""
    channel = torch.exp(2 * torch.randn(k, device=DEV, generator=generator))
    return (torch.randn((rows, k), device=DEV, generator=generator) * channel).bfloat16()


def check_quantize_is_four_over_six() -> None:
    """Every dequantized activation equals Four Over Six's reference, but for the rare tie a different fp32 rounding
    of ``x / scale`` breaks the other way."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    x = _activations(4096, 384, generator)
    data, scales, global_scale = quantize_rows_nvfp4(x)
    mine = _decode(data, scales) * global_scale[:, None]
    reference = _four_over_six(x)
    differing = ((mine - reference).abs() > 1e-6 * reference.abs()).float().mean().item()
    assert differing < 1e-3, f"{differing:.2e} of the quantized activations differ from Four Over Six's"
    zero = quantize_rows_nvfp4(torch.zeros((4, 384), device=DEV, dtype=torch.bfloat16))
    assert all(int(t.float().abs().sum()) == 0 for t in zero), "an all-zero row must quantize to zeros"
    log(f"  quantize: {differing:.1e} of values off Four Over Six's reference")


def check_matches_dequantized_matmul() -> None:
    """The output equals an fp32 matmul of the dequantized activation and weight, to the bf16 output's rounding."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    for name, bank in _banks():
        x = _activations(sum(COUNTS), bank.in_features, generator)
        data, scales, global_scale = quantize_rows_nvfp4(x)
        activation = _decode(data, scales) * global_scale[:, None]
        per_group = bank.global_scale.reshape(bank.num_experts, -1)
        row_global = per_group.repeat_interleave(bank.out_features // per_group.shape[1], dim=1)
        weight = _decode(bank.data, bank.scales) * row_global[..., None]
        expected = torch.cat([rows @ w.t() for rows, w in zip(activation.split(list(COUNTS)), weight, strict=True)])
        out = nvfp4_grouped_mm(x, bank.data, bank.scales, bank.global_scale, _offs())
        error = ((out.float() - expected).norm() / expected.norm()).item()
        assert error < 4e-3, f"{name}: relative error {error:.2e} against the dequantized matmul"
        log(f"  {name}: relative error {error:.1e} against the dequantized matmul")


def check_bank_forward_and_input_grad() -> None:
    """A bank that quantizes its activations runs the W4A4 GEMM forward and the bf16 bank's input gradient, the same
    on a second forward of the same input (a checkpoint's recompute)."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    for name, bank in _banks():
        x = _activations(sum(COUNTS), bank.in_features, generator).requires_grad_(True)
        grad = torch.randn((sum(COUNTS), bank.out_features), device=DEV, generator=generator).bfloat16()
        out = frozen_bank_grouped_mm(x, bank, offs=_offs())
        again = frozen_bank_grouped_mm(x.detach(), bank, offs=_offs())
        out.backward(grad)
        assert torch.equal(out, nvfp4_grouped_mm(x.detach(), bank.data, bank.scales, bank.global_scale, _offs()))
        assert torch.equal(out, again), f"{name}: a recompute of the same input differs"
        weight = bank.dequantize_linear().float()
        expected = torch.cat([g.float() @ w for g, w in zip(grad.split(list(COUNTS)), weight, strict=True)])
        error = ((x.grad.float() - expected).norm() / expected.norm()).item()
        assert error < 4e-3, f"{name}: input gradient relative error {error:.2e} against the bf16 bank's"
        log(f"  {name}: W4A4 forward, bf16 input gradient")


def test_quantize_is_four_over_six():
    check_quantize_is_four_over_six()


def test_matches_dequantized_matmul():
    check_matches_dequantized_matmul()


def test_bank_forward_and_input_grad():
    check_bank_forward_and_input_grad()


@gpu_test_main(exact_world_size=1, prefix="nvfp4_mma", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "quantize_is_four_over_six", check_quantize_is_four_over_six)
    record_check(checks, "matches_dequantized_matmul", check_matches_dequantized_matmul)
    record_check(checks, "bank_forward_and_input_grad", check_bank_forward_and_input_grad)
    return {"checks": checks}


if __name__ == "__main__":
    run()
