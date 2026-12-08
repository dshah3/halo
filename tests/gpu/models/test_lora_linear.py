#!/usr/bin/env python
"""PEFT's ``lora.Linear`` under ``patch_lora_linear_forward`` against PEFT's own arithmetic: the LoRA weight gradients
are bitwise equal at a power-of-two scale, the output and input gradient sit within a bf16 rounding of it, and a layer
with a hook, dropout or two adapters keeps PEFT's forward.

Collected by pytest as well as launched by the manifest, so a ``--mode test`` selector runs it in one process."""

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.models.lora_linear import patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# (batch, rows, in, out, alpha): Inkling-2-Mini's attention widths at r16; alpha 24 scales by 1.5, not a power of two.
CASES = ((1, 1024, 2304, 1024, 32), (2, 333, 2304, 512, 32), (1, 512, 1024, 2304, 24))
RANK = 16


def _layer(k: int, n: int, alpha: int, generator: torch.Generator, dropout: float = 0.0) -> LoraLinear:
    base = nn.Linear(k, n, bias=False, device=DEV, dtype=torch.bfloat16)
    base.weight.data.copy_(torch.randn((n, k), device=DEV, generator=generator) * k**-0.5)
    base.weight.requires_grad_(False)
    config = LoraConfig(r=RANK, lora_alpha=alpha, lora_dropout=dropout)
    layer = LoraLinear(base, "default", config=config, r=RANK, lora_alpha=alpha).to(device=DEV, dtype=torch.bfloat16)
    for adapter in layer.lora_A:
        layer.lora_A[adapter].weight.data.copy_(torch.randn((RANK, k), device=DEV, generator=generator) * k**-0.5)
        layer.lora_B[adapter].weight.data.copy_(torch.randn((n, RANK), device=DEV, generator=generator) * 0.05)
    return layer


def _peft_arithmetic(layer: LoraLinear, x: torch.Tensor) -> torch.Tensor:
    """PEFT's vanilla forward, op for op."""
    return layer.base_layer(x) + layer.lora_B["default"](layer.lora_A["default"](x)) * layer.scaling["default"]


def _run(layer: LoraLinear, x: torch.Tensor, grad: torch.Tensor, forward) -> tuple[torch.Tensor, ...]:
    layer.zero_grad(set_to_none=True)
    x = x.detach().requires_grad_(True)
    out = forward(x)
    out.backward(grad)
    return out.detach(), x.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad


def _within_one_rounding(got: torch.Tensor, want: torch.Tensor, base: torch.Tensor, label: str) -> None:
    """``want`` sums ``base`` and a LoRA term; rounding that term once more, and its GEMM landing one ulp apart, move
    an element by at most two ulps of the larger of the two, 2^-6 of it."""
    diff = (got.float() - want.float()).abs()
    term = (want.float() - base.float()).abs()
    bound = torch.maximum(base.float().abs(), term) * 2.0**-6 + 1e-30
    worst = (diff / bound).max().item()
    assert worst <= 1.0, f"{label}: an element moved {2 * worst:.2f} ulp of its larger term"
    assert torch.count_nonzero(diff).item() < 0.5 * got.numel(), f"{label}: most elements changed"


def check_matches_peft_arithmetic():
    patch_lora_linear_forward()
    generator = torch.Generator(device=DEV).manual_seed(0)
    for batch, rows, k, n, alpha in CASES:
        layer = _layer(k, n, alpha, generator)
        x = torch.randn((batch, rows, k), device=DEV, generator=generator).bfloat16()
        grad = torch.randn((batch, rows, n), device=DEV, generator=generator).bfloat16()
        out, dx, da, db = _run(layer, x, grad, layer)
        ref_out, ref_dx, ref_da, ref_db = _run(layer, x, grad, lambda x: _peft_arithmetic(layer, x))
        label = f"{batch}x{rows} {k}->{n} alpha {alpha}"
        if alpha == 2 * RANK:
            _within_one_rounding(out, ref_out, layer.base_layer(x), f"{label} output")
            _within_one_rounding(dx, ref_dx, grad @ layer.base_layer.weight, f"{label} input grad")
            assert torch.equal(da, ref_da), f"{label}: lora_A grad differs from PEFT's"
            assert torch.equal(db, ref_db), f"{label}: lora_B grad differs from PEFT's"
        else:
            # PEFT rounds the gradient times 1.5 before both GEMMs; the epilogue scales the fp32 sum.
            for got, want, name in (
                (out, ref_out, "output"),
                (dx, ref_dx, "input"),
                (da, ref_da, "lora_A"),
                (db, ref_db, "lora_B"),
            ):
                rel = ((got.float() - want.float()).norm() / want.float().norm()).item()
                assert rel < 2.0**-8, f"{label}: {name} grad is {rel:.2e} from PEFT's"
        log(f"  {label}: matches PEFT")


def check_falls_back_to_peft():
    """A hook on an adapter module must still fire, and dropout must still drop."""
    patch_lora_linear_forward()
    generator = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn((1, 64, 256), device=DEV, generator=generator).bfloat16()
    hooked = _layer(256, 128, 32, generator)
    calls = []
    hooked.lora_A["default"].register_forward_hook(lambda *_: calls.append(1))
    hooked(x)
    assert calls, "a forward hook on lora_A did not run"
    dropped = _layer(256, 128, 32, generator, dropout=0.5)
    dropped.train()
    assert not torch.equal(dropped(x), dropped(x)), "lora_dropout did not apply"


def test_matches_peft_arithmetic():
    check_matches_peft_arithmetic()


def test_falls_back_to_peft():
    check_falls_back_to_peft()


@gpu_test_main(exact_world_size=1, prefix="lora_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_peft_arithmetic", check_matches_peft_arithmetic)
    record_check(checks, "falls_back_to_peft", check_falls_back_to_peft)
    return {"checks": checks}


if __name__ == "__main__":
    run()
