#!/usr/bin/env python
"""Inkling 2's attention glue on CUDA, where one Triton kernel per direction replaces each eager chain: the unweighted
RMS norm, the L2 clip, its scaled and log-scaled forms and the gated output projection match upstream's forwards,
output and input gradients, at fp32 tightly and at bf16 to its rounding."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2 import modeling_inkling2 as modeling

from halo.models.families.inkling2 import (
    UPSTREAM_ATTENTION_GLUE_FORWARDS,
    _gated_output_projection_forward,
    _l2_clip_forward,
    _log_scaled_l2_clip_forward,
    _scaled_l2_clip_forward,
    _unweighted_rms_norm_forward,
    _warm_attention_glue,
)
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
TOKENS, HEADS, HEAD_DIM, HIDDEN = 512, 8, 64, 768
# The clip threshold sits inside the spread of the head norms, so some vectors clip and some pass.
THRESHOLD = 8.0
TOLERANCES = {torch.float32: {"rtol": 1e-5, "atol": 1e-5}, torch.bfloat16: {"rtol": 2e-2, "atol": 2e-2}}


def _outputs_and_grads(forward, inputs, generator):
    out = forward(*inputs)
    probe = torch.randn(out.shape, device=DEV, generator=generator)
    leaves = [x for x in inputs if isinstance(x, torch.Tensor) and x.requires_grad]
    return out.detach(), torch.autograd.grad((out.float() * probe).sum(), leaves)


def _assert_match(label, fused, upstream, inputs, dtype):
    want = _outputs_and_grads(upstream, inputs, torch.Generator(device=DEV).manual_seed(1))
    got = _outputs_and_grads(fused, inputs, torch.Generator(device=DEV).manual_seed(1))
    assert got[0].dtype == want[0].dtype, f"{label}: output {got[0].dtype}, upstream {want[0].dtype}"
    torch.testing.assert_close(got[0], want[0], **TOLERANCES[dtype], msg=lambda m: f"{label} forward: {m}")
    for index, (got_grad, want_grad) in enumerate(zip(got[1], want[1], strict=True)):
        assert got_grad.dtype == want_grad.dtype, f"{label} grad {index}: {got_grad.dtype}, upstream {want_grad.dtype}"
        torch.testing.assert_close(
            got_grad, want_grad, **TOLERANCES[dtype], msg=lambda m, i=index: f"{label} grad {i}: {m}"
        )


def _heads(dtype, generator, spread=1.5):
    return (
        (torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, generator=generator) * spread).to(dtype).requires_grad_()
    )


def _frozen_scale(module, generator):
    with torch.no_grad():
        module.scale.copy_(torch.rand(module.scale.shape, device=DEV, generator=generator) + 0.5)
    module.scale.requires_grad_(False)
    return module


def check_head_norms(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    positions = torch.arange(TOKENS, device=DEV)[None]
    config = SimpleNamespace(log_scaling_alpha=0.25, log_scaling_n_floor=64)
    cases = (
        ("UnweightedRMSNorm", _unweighted_rms_norm_forward, modeling.Inkling2UnweightedRMSNorm(eps=1e-6), ()),
        ("L2Clip", _l2_clip_forward, modeling.Inkling2L2Clip(THRESHOLD), ()),
        (
            "ScaledL2Clip",
            _scaled_l2_clip_forward,
            _frozen_scale(modeling.Inkling2ScaledL2Clip(HEADS, HEAD_DIM, THRESHOLD).to(DEV), generator),
            (positions,),
        ),
        (
            "LogScaledL2Clip",
            _log_scaled_l2_clip_forward,
            _frozen_scale(modeling.Inkling2LogScaledL2Clip(config, HEADS, HEAD_DIM, THRESHOLD).to(DEV), generator),
            (positions,),
        ),
    )
    for name, patched, module, extra in cases:
        upstream = UPSTREAM_ATTENTION_GLUE_FORWARDS[f"Inkling2{name}"]
        fused = patched(upstream)
        _assert_match(
            f"{name} {dtype}",
            lambda x, *rest, f=fused, m=module: f(m, x, *rest),
            lambda x, *rest, m=module, u=upstream: u(m, x, *rest),
            (_heads(dtype, generator), *extra),
            dtype,
        )


def test_head_norms_fp32():
    check_head_norms(torch.float32)


def test_head_norms_bf16():
    check_head_norms(torch.bfloat16)


def test_gated_output_projection():
    generator = torch.Generator(device=DEV).manual_seed(2)
    config = SimpleNamespace(hidden_size=HIDDEN)
    for dtype in (torch.float32, torch.bfloat16):
        module = modeling.Inkling2GatedOutputProjection(config, HEADS, HEAD_DIM).to(DEV, dtype)
        attn = torch.randn(1, TOKENS, HEADS * HEAD_DIM, device=DEV, generator=generator).to(dtype).requires_grad_()
        hidden = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).to(dtype).requires_grad_()
        upstream = UPSTREAM_ATTENTION_GLUE_FORWARDS["Inkling2GatedOutputProjection"]
        fused = _gated_output_projection_forward(upstream)
        _assert_match(
            f"GatedOutputProjection {dtype}",
            lambda a, h, f=fused, m=module: f(m, a, h),
            lambda a, h, m=module: upstream(m, a, h),
            (attn, hidden),
            dtype,
        )


def test_warm_up_covers_the_attention_modules():
    """The load-time warm-up runs forward and backward through each module it finds."""
    config = SimpleNamespace(hidden_size=HIDDEN)
    modules = torch.nn.ModuleList(
        [
            modeling.Inkling2GatedOutputProjection(config, HEADS, HEAD_DIM).to(DEV, torch.bfloat16),
        ]
    )
    _warm_attention_glue(modules)


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention_glue", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "head_norms_fp32", test_head_norms_fp32)
    record_check(checks, "head_norms_bf16", test_head_norms_bf16)
    record_check(checks, "gated_output_projection", test_gated_output_projection)
    record_check(checks, "warm_up", test_warm_up_covers_the_attention_modules)
    return {"checks": checks}


if __name__ == "__main__":
    run()
