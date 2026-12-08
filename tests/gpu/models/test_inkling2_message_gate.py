#!/usr/bin/env python
"""Inkling-2-Mini's message gate on CUDA, where one kernel normalizes hidden state and message for the gate projections
and one mixes them. Each kernel matches its eager ops in fp32, forward and input gradients; the norms' backward adding
the mix's input gradients leaves them bitwise what autograd's sum gives; the whole gate matches the
eager gate on the same GPU, with the gate projections at fp32 (the pin) and at the run dtype, at Mini's width over
1,024 tokens: tightly with an fp32 down projection, to 1% relative error with a bf16 one, where an ulp of difference
in the norms flips a rounding the projections carry on."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.loop_message_gate import InputGradients, gated_message_mix, normalized_pair
from halo.models.families.inkling2 import _eager_message_gate, _message_gate_forward
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
HIDDEN, RANK, TOKENS = 2304, 64, 1024
EPS = 1e-6
TIGHT = {"rtol": 1e-5, "atol": 1e-5}
# Relative Frobenius error: a bf16 weight gradient sums 1,024 tokens, so a flipped rounding upstream of it moves
# entries that nearly cancel by many of their own ulps.
BF16_RELATIVE_ERROR = 1e-2


def _gradients(forward, inputs, probe):
    out = forward(*inputs)
    return out.detach(), torch.autograd.grad((out * probe).sum(), inputs)


def _close(label, got, want, tolerance):
    if tolerance is None:
        error = ((got - want).norm() / want.norm()).item()
        assert error < BF16_RELATIVE_ERROR, f"{label}: relative error {error:.2e}"
    else:
        torch.testing.assert_close(got, want, **tolerance, msg=lambda m: f"{label}: {m}")


def _assert_match(label, names, got, want, tolerance):
    """``tolerance`` None compares by relative Frobenius error."""
    _close(f"{label} forward", got[0], want[0], tolerance)
    for name, got_grad, want_grad in zip(names, got[1], want[1], strict=True):
        assert got_grad.dtype == want_grad.dtype, f"{label} d{name}: {got_grad.dtype}, eager {want_grad.dtype}"
        _close(f"{label} d{name}", got_grad.float(), want_grad.float(), tolerance)


def _randn(*shape, generator, dtype=torch.float32):
    return torch.randn(*shape, device=DEV, dtype=dtype, generator=generator).requires_grad_()


def test_normalized_pair_matches_eager_norms():
    generator = torch.Generator(device=DEV).manual_seed(1)
    first, second = _randn(TOKENS, HIDDEN, generator=generator), _randn(TOKENS, HIDDEN, generator=generator)
    probe = torch.randn(TOKENS, 2 * HIDDEN, device=DEV, generator=generator)

    def eager(a, b):
        return torch.cat([a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + EPS) for a in (a, b)], dim=-1)

    _assert_match(
        "normalized_pair",
        ("first", "second"),
        _gradients(lambda a, b: normalized_pair(a, b, EPS, torch.float32), (first, second), probe),
        _gradients(eager, (first, second), probe),
        TIGHT,
    )


def test_gated_message_mix_matches_eager():
    generator = torch.Generator(device=DEV).manual_seed(2)
    inputs = tuple(_randn(TOKENS, HIDDEN, generator=generator) for _ in range(4))
    probe = torch.randn(TOKENS, HIDDEN, device=DEV, generator=generator)
    _assert_match(
        "gated_message_mix",
        ("hidden", "message", "forget", "gain"),
        _gradients(gated_message_mix, inputs, probe),
        _gradients(lambda h, m, f, g: (1 - torch.tanh(f)) * h + torch.tanh(g) * m, inputs, probe),
        TIGHT,
    )


def test_shared_input_gradients_match_autograd_sum():
    generator = torch.Generator(device=DEV).manual_seed(3)
    hidden, message = _randn(TOKENS, HIDDEN, generator=generator), _randn(TOKENS, HIDDEN, generator=generator)
    probe = torch.randn(TOKENS, HIDDEN, device=DEV, generator=generator)

    def gate(shared):
        def forward(h, m):
            pair = normalized_pair(h, m, EPS, torch.float32, shared)
            return gated_message_mix(h, m, pair[:, :HIDDEN] * 0.5, pair[:, HIDDEN:] * 2.0, shared)

        return forward

    summed = _gradients(gate(None), (hidden, message), probe)
    fused = _gradients(gate(InputGradients()), (hidden, message), probe)
    for name, got, want in zip(("hidden", "message"), fused[1], summed[1], strict=True):
        assert torch.equal(got, want), f"d{name}: max gap {(got - want).abs().max().item():.3e}"


def check_gate_matches_eager(down_dtype: torch.dtype, gate_dtype: torch.dtype, tolerance: dict | None) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, loop_gate_rank=RANK, rms_norm_eps=EPS)
    module = Inkling2LoopMessageGate(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(0)
    for parameter in module.parameters():
        torch.nn.init.normal_(parameter, std=0.05, generator=generator)
    module.down_proj.to(down_dtype)
    module.forget_gate_proj.to(gate_dtype)
    module.message_gate_proj.to(gate_dtype)
    hidden = _randn(1, TOKENS, HIDDEN, generator=generator)
    message = _randn(1, TOKENS, HIDDEN, generator=generator)
    probe = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator)
    inputs = (hidden, message, *module.parameters())
    names = ("hidden", "message", "down_proj", "forget_gate_proj", "message_gate_proj")
    _assert_match(
        f"gate, {down_dtype} down projection, {gate_dtype} gate projections",
        names,
        _gradients(lambda h, m, *_: _message_gate_forward(module, h, m), inputs, probe),
        _gradients(lambda h, m, *_: _eager_message_gate(module, h, m), inputs, probe),
        tolerance,
    )


def test_fp32_gate_matches_eager():
    check_gate_matches_eager(torch.float32, torch.float32, {"rtol": 1e-4, "atol": 1e-4})


def test_bf16_down_projection_matches_eager():
    for gate_dtype in (torch.float32, torch.bfloat16):
        check_gate_matches_eager(torch.bfloat16, gate_dtype, None)


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "normalized_pair", test_normalized_pair_matches_eager_norms)
    record_check(checks, "gated_message_mix", test_gated_message_mix_matches_eager)
    record_check(checks, "shared_input_gradients", test_shared_input_gradients_match_autograd_sum)
    record_check(checks, "fp32_gate", test_fp32_gate_matches_eager)
    record_check(checks, "bf16_down_projection", test_bf16_down_projection_matches_eager)
    return {"checks": checks}


if __name__ == "__main__":
    run()
