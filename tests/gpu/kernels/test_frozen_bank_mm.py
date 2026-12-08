#!/usr/bin/env python
"""The grouped GEMM that decodes a frozen NVFP4 or MXFP8 expert bank in registers (``bank_grouped_mm``) equals a
dequant of the bank followed by a grouped GEMM: its decode gives transformers' bf16 weights exactly, for the forward
and the input gradient, with experts that receive no rows, an NVFP4 global per gate/up half, and ``K`` a multiple of
128 but not 256 (Inkling-2-Mini's down projection). ``frozen_bank_grouped_mm`` routes few rows per expert to it and
many to the dequant, and both give the same values and input gradient.

Collected by pytest as well as launched by the manifest, so a ``--mode test`` selector runs it in one process."""

import torch

from halo.kernels.lowp import frozen_bank
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from halo.kernels.lowp.frozen_bank_mm_triton import bank_grouped_mm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# (N, K): a gate/up and a down at K a multiple of 128 only.
SHAPES = ((512, 384), (384, 256))
# Rows per expert, zero for an expert routed nothing, the first and last included.
COUNTS = (0, 37, 0, 130, 1, 64, 200, 0)


def _bank(quant_format: str, n: int, k: int, generator: torch.Generator, groups: int = 1) -> FrozenExpertBank:
    experts = len(COUNTS)
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
        scales = (torch.rand((experts, n, k // 16), device=DEV, generator=generator) * 448).to(torch.float8_e4m3fn)
        global_scale = torch.rand((experts, groups), device=DEV, generator=generator) * 1e-2 + 1e-4
        return FrozenExpertBank("nvfp4", data, scales, global_scale.squeeze(1) if groups == 1 else global_scale)
    data = (torch.randn((experts, n, k), device=DEV, generator=generator) * 100).clamp(-448, 448)
    scales = torch.randint(110, 130, (experts, n, k // 32), dtype=torch.uint8, device=DEV, generator=generator)
    return FrozenExpertBank("mxfp8", data.to(torch.float8_e4m3fn), scales)


def _transformers_dequant(bank: FrozenExpertBank) -> torch.Tensor:
    """bf16 ``[E, N, K]`` as transformers' Inkling-2-Mini conversion computes it: element times block scale, exact in
    fp32, then times the global in one rounding."""
    experts, n = bank.num_experts, bank.out_features
    if bank.quant_format == "mxfp8":
        values = bank.data.float().view(experts, n, -1, 32)
        return (values * torch.exp2(bank.scales.float() - 127)[..., None]).view(experts, n, -1).bfloat16()
    lut = torch.tensor(E2M1, device=DEV)
    codes = torch.stack((bank.data & 0x0F, bank.data >> 4), dim=-1).view(experts, n, -1, 16).long()
    values = lut[codes] * bank.scales.float()[..., None]
    per_group = bank.global_scale.reshape(experts, -1)
    row_global = per_group.repeat_interleave(n // per_group.shape[1], dim=1)
    return (values * row_global[:, :, None, None]).view(experts, n, -1).bfloat16()


def _offs(counts=COUNTS) -> torch.Tensor:
    return torch.tensor(counts, device=DEV).cumsum(0).to(torch.int32)


def _per_expert(a: torch.Tensor, weights: torch.Tensor, counts=COUNTS) -> torch.Tensor:
    """fp32 ``a``'s rows per expert times that expert's ``weights`` (``[E, contracted, width]``)."""
    return torch.cat([rows.float() @ w.float() for rows, w in zip(a.split(list(counts)), weights, strict=True)])


def _close(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    error = (actual.float() - expected).abs().max().item()
    bound = 2e-2 * expected.abs().max().item()
    assert error <= bound, f"{what}: max error {error:.3e} over {bound:.3e}"


def _banks():
    generator = torch.Generator(device=DEV).manual_seed(0)
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            yield f"{quant_format} [{n}, {k}]", _bank(quant_format, n, k, generator)
    yield "nvfp4 [512, 384] per-half global", _bank("nvfp4", 512, 384, generator, groups=2)


def check_decode_is_exact() -> None:
    """An identity block per expert reads the decoded weight back, so each value must equal transformers' dequant."""
    for name, bank in _banks():
        weight = _transformers_dequant(bank)
        directions = ((True, bank.out_features, bank.in_features), (False, bank.in_features, bank.out_features))
        for contract_k, width, contracted in directions:
            counts = [contracted] * bank.num_experts
            eye = torch.eye(contracted, device=DEV, dtype=torch.bfloat16).repeat(bank.num_experts, 1)
            out = bank_grouped_mm(eye, bank.data, bank.scales, bank.global_scale, _offs(counts), contract_k=contract_k)
            expected = (weight.transpose(1, 2) if contract_k else weight).reshape(-1, width)
            differing = int((out != expected).sum())
            assert differing == 0, f"{name} contract_k={contract_k}: {differing} decoded values differ"
        log(f"  {name}: decode equals transformers' dequant in both directions")


def check_matches_dequant_then_grouped_mm() -> None:
    """Forward ``[T, K] @ W.T`` and input gradient ``[T, N] @ W`` against the dequantized bank, empty experts in."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    rows = sum(COUNTS)
    for name, bank in _banks():
        weight = bank.dequantize_linear()
        a = torch.randn((rows, bank.in_features), device=DEV, generator=generator).bfloat16()
        grad = torch.randn((rows, bank.out_features), device=DEV, generator=generator).bfloat16()
        forward = bank_grouped_mm(a, bank.data, bank.scales, bank.global_scale, _offs(), contract_k=True)
        dgrad = bank_grouped_mm(grad, bank.data, bank.scales, bank.global_scale, _offs(), contract_k=False)
        _close(forward, _per_expert(a, weight.transpose(1, 2)), f"{name} forward")
        _close(dgrad, _per_expert(grad, weight), f"{name} dgrad")
        log(f"  {name}: forward and dgrad match the dequantized bank")


def check_autograd_routes_by_rows_per_expert() -> None:
    """``frozen_bank_grouped_mm`` at few rows per expert (the in-register decode) and at many (the whole-bank dequant):
    the same output and input gradient as the dequantized bank."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    many = frozen_bank._DECODE_IN_GEMM_MAX_ROWS_PER_EXPERT * 2
    for name, bank in _banks():
        weight = bank.dequantize_linear()
        for counts in (COUNTS, tuple(0 if c == 0 else many for c in COUNTS)):
            offs = _offs(counts)
            a = torch.randn((sum(counts), bank.in_features), device=DEV, generator=generator).bfloat16()
            grad = torch.randn((sum(counts), bank.out_features), device=DEV, generator=generator).bfloat16()
            a.requires_grad_(True)
            out = frozen_bank_grouped_mm(a, bank, offs=offs)
            out.backward(grad)
            _close(out, _per_expert(a.detach(), weight.transpose(1, 2), counts), f"{name} {max(counts)} rows forward")
            _close(a.grad, _per_expert(grad, weight, counts), f"{name} {max(counts)} rows input grad")
        log(f"  {name}: both routes match the dequantized bank")


def test_decode_is_exact():
    check_decode_is_exact()


def test_matches_dequant_then_grouped_mm():
    check_matches_dequant_then_grouped_mm()


def test_autograd_routes_by_rows_per_expert():
    check_autograd_routes_by_rows_per_expert()


@gpu_test_main(exact_world_size=1, prefix="frozen_bank_mm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "decode_is_exact", check_decode_is_exact)
    record_check(checks, "matches_dequant_then_grouped_mm", check_matches_dequant_then_grouped_mm)
    record_check(checks, "autograd_routes_by_rows_per_expert", check_autograd_routes_by_rows_per_expert)
    return {"checks": checks}


if __name__ == "__main__":
    run()
