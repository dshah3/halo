#!/usr/bin/env python
"""The frozen-weight RMS norm kernel on CUDA against ``F.rms_norm`` in fp32 with the cast after it: outputs at the
weight's dtype within one rounding of it, input gradients to fp32 round-off, over widths on and off a power of two
and several rows. The gemma-mode native norm that hands back the weight's dtype runs the kernel on a frozen weight and
keeps ``F.rms_norm`` with a weight gradient on a trained one."""

import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from halo.kernels.frozen_rms_norm import frozen_rms_norm
from halo.model_loading.liger.fused_modules import _native_rms_norm_class, _warm_frozen_rms_norms
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
EPS = 1e-6
SHAPES = ((1, 1000, 2304), (3, 257, 1024), (2, 64, 200), (5, 4608))
# Share of outputs whose narrow rounding may flip when the mean of squares reduces in another order.
MAX_FLIPPED = 0.01


def _inputs(shape, dtype, generator):
    x = torch.randn(shape, device=DEV, generator=generator) * 3 + 0.5
    weight = (torch.rand(shape[-1], device=DEV, generator=generator) * 2.7 + 0.3).to(dtype)
    probe = torch.randn(shape, device=DEV, generator=generator).to(dtype)
    return x, weight, probe


def _reference(x, weight, probe):
    x = x.detach().requires_grad_()
    out = F.rms_norm(x, (x.shape[-1],), weight.float(), EPS)
    (grad,) = torch.autograd.grad(out, x, probe.float())
    return out.to(weight.dtype), grad


def check_matches_rms_norm(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for shape in SHAPES:
        x, weight, probe = _inputs(shape, dtype, generator)
        want_out, want_grad = _reference(x, weight, probe)
        leaf = x.detach().requires_grad_()
        out = frozen_rms_norm(leaf, weight, EPS)
        (grad,) = torch.autograd.grad(out, leaf, probe)
        label = f"{dtype} {shape}"
        assert out.dtype == dtype and grad.dtype == torch.float32, label
        ulp = torch.finfo(dtype).eps * want_out.float().abs().clamp_min(torch.finfo(dtype).tiny)
        assert ((out.float() - want_out.float()).abs() <= ulp).all(), f"{label}: an output is off by over one ulp"
        flipped = (out != want_out).float().mean().item()
        assert flipped <= MAX_FLIPPED, f"{label}: {flipped:.2%} of outputs round differently"
        error = ((grad - want_grad).norm() / want_grad.norm()).item()
        assert error < 1e-5, f"{label}: input gradient relative error {error:.2e}"


def test_matches_rms_norm_bf16():
    check_matches_rms_norm(torch.bfloat16)


def test_matches_rms_norm_fp16():
    check_matches_rms_norm(torch.float16)


def _norm(output: str, width: int = 2304) -> torch.nn.Module:
    norm = _native_rms_norm_class(Inkling2LoopRMSNorm, casting_mode="gemma", output=output)(width, EPS)
    norm = norm.to(DEV, torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(0.3, 3.0)
    return norm


def test_weight_output_runs_the_kernel_on_a_frozen_weight():
    norm = _norm("weight").requires_grad_(False)
    x = torch.randn(1, 64, 2304, device=DEV, requires_grad=True)
    out = norm(x)
    assert out.dtype == torch.bfloat16 and "FrozenRmsNorm" in type(out.grad_fn).__name__, out.grad_fn
    assert torch.equal(out, frozen_rms_norm(x, norm.weight, EPS))


def test_weight_output_keeps_rms_norm_on_a_trained_weight():
    norm = _norm("weight")
    x = torch.randn(1, 64, 2304, device=DEV, requires_grad=True)
    out = norm(x)
    assert out.dtype == torch.bfloat16 and "FrozenRmsNorm" not in type(out.grad_fn).__name__
    want = F.rms_norm(x, (2304,), norm.weight.float(), EPS).to(torch.bfloat16)
    assert torch.equal(out, want)
    (weight_grad,) = torch.autograd.grad(out.float().sum(), norm.weight)
    assert weight_grad.abs().sum() > 0


def test_input_output_keeps_the_input_dtype():
    norm = _norm("input").requires_grad_(False)
    x = torch.randn(1, 64, 2304, device=DEV)
    out = norm(x)
    assert out.dtype == torch.float32
    assert torch.equal(out, F.rms_norm(x, (2304,), norm.weight.float(), EPS))


def test_warm_up_covers_the_norms():
    _warm_frozen_rms_norms(torch.nn.ModuleList([_norm("weight"), _norm("weight", 200)]))


@gpu_test_main(exact_world_size=1, prefix="frozen_rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_rms_norm_bf16", test_matches_rms_norm_bf16)
    record_check(checks, "matches_rms_norm_fp16", test_matches_rms_norm_fp16)
    record_check(checks, "frozen_weight_runs_kernel", test_weight_output_runs_the_kernel_on_a_frozen_weight)
    record_check(checks, "trained_weight_keeps_rms_norm", test_weight_output_keeps_rms_norm_on_a_trained_weight)
    record_check(checks, "input_output_keeps_dtype", test_input_output_keeps_the_input_dtype)
    record_check(checks, "warm_up", test_warm_up_covers_the_norms)
    return {"checks": checks}


if __name__ == "__main__":
    run()
