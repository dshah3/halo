#!/usr/bin/env python
"""Inkling 2's short convolution on CUDA, where one Triton kernel per direction replaces the eager chain around the
``causal_conv1d`` kernel: on rows of one document its output and input gradient equal upstream's bitwise, for both
modeling modules, run-dtype and fp32 input, several rows and a width off the tile."""

import torch
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2_loop import modeling_inkling2_loop

from halo.models.families.inkling2 import (
    UPSTREAM_SHORT_CONVOLUTION_FORWARDS,
    _short_convolution_forward,
    _warm_short_convolutions,
)
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
TAPS = 4
CASES = ((1, 1000, 2304), (3, 257, 1024), (2, 64, 200))


def _convolution(cls, width: int, generator: torch.Generator) -> torch.nn.Module:
    module = cls(width, TAPS, layer_idx=0, conv_idx=2).to(DEV, torch.bfloat16)
    with torch.no_grad():
        module.conv1d.weight.copy_(torch.randn(module.conv1d.weight.shape, device=DEV, generator=generator) * 0.5)
    module.conv1d.weight.requires_grad_(False)
    return module


def _output_and_grad(forward, module, x, probe):
    x = x.detach().requires_grad_()
    out = forward(module, x)
    (grad,) = torch.autograd.grad(out, x, probe)
    return out.detach(), grad, out.grad_fn


def check_matches_upstream(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for prefix, modeling in (("Inkling2", modeling_inkling2), ("Inkling2Loop", modeling_inkling2_loop)):
        upstream = UPSTREAM_SHORT_CONVOLUTION_FORWARDS[f"{prefix}ShortConvolution"]
        fused = _short_convolution_forward(upstream)
        for batch, tokens, width in CASES:
            module = _convolution(getattr(modeling, f"{prefix}ShortConvolution"), width, generator)
            x = (torch.randn(batch, tokens, width, device=DEV, generator=generator) * 3).to(dtype)
            probe = torch.randn(batch, tokens, width, device=DEV, generator=generator).to(dtype)
            want = _output_and_grad(upstream, module, x, probe)
            got = _output_and_grad(fused, module, x, probe)
            label = f"{prefix} {dtype} {batch}x{tokens}x{width}"
            assert "ShortConvolution" in type(got[2]).__name__, f"{label}: the fused kernel did not run"
            assert got[0].dtype == want[0].dtype and got[1].dtype == want[1].dtype, label
            assert torch.equal(got[0], want[0]), f"{label} forward: max diff {(got[0] - want[0]).abs().max()}"
            assert torch.equal(got[1], want[1]), f"{label} input grad: max diff {(got[1] - want[1]).abs().max()}"


def test_matches_upstream_bf16():
    check_matches_upstream(torch.bfloat16)


def test_matches_upstream_fp32():
    check_matches_upstream(torch.float32)


def test_trained_weight_keeps_upstream():
    """A convolution whose weight trains runs upstream's forward and gets its weight gradient."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    upstream = UPSTREAM_SHORT_CONVOLUTION_FORWARDS["Inkling2LoopShortConvolution"]
    module = _convolution(modeling_inkling2_loop.Inkling2LoopShortConvolution, 256, generator)
    module.conv1d.weight.requires_grad_(True)
    x = torch.randn(1, 32, 256, device=DEV, generator=generator).to(torch.bfloat16)
    out = _short_convolution_forward(upstream)(module, x)
    torch.autograd.grad(out.float().sum(), module.conv1d.weight)


def test_warm_up_covers_the_convolutions():
    generator = torch.Generator(device=DEV).manual_seed(2)
    _warm_short_convolutions(_convolution(modeling_inkling2_loop.Inkling2LoopShortConvolution, 64, generator))


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_upstream_bf16", test_matches_upstream_bf16)
    record_check(checks, "matches_upstream_fp32", test_matches_upstream_fp32)
    record_check(checks, "trained_weight_keeps_upstream", test_trained_weight_keeps_upstream)
    record_check(checks, "warm_up", test_warm_up_covers_the_convolutions)
    return {"checks": checks}


if __name__ == "__main__":
    run()
