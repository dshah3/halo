#!/usr/bin/env python
"""The fused loss on Inkling-2-Mini's softcapped head, at the release's width and vocabulary, against the head's own
forward: the loss under a completion-only mask and ``num_items_in_batch``, the input gradient, and the transient memory
the logits plane no longer takes. The backbone is a stand-in returning fixed hidden states, so only the head differs."""

import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 0
HIDDEN, VOCAB = 2304, 200058
LENGTHS = (1024, 8192)
# Logits of std ~8 against the cap of 30: the tails saturate, so a dropped or misplaced softcap moves the loss.
HIDDEN_SCALE = 8.0
IGNORED_FRACTION = 0.25
# Both sides reduce in fp32 and differ only in tanh's implementation and the summation order.
LOSS_RTOL = 1e-4
# The input gradient is one bf16 GEMM on each side, scaled before (stock) or after (fused) its rounding.
DH_MAX_REL = 2e-2
DH_COS_MIN = 0.9999
# The stock head holds several fp32 [T, V] planes; the fused one a bf16 chunk of ``LOGIT_CHUNK_ELEMENTS``.
MEMORY_RATIO_MAX = 0.1


def _mini_head(device) -> tuple[nn.Module, dict]:
    """A tiny Mini whose head is the release's shape and whose backbone returns ``holder["hidden"]``."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=device, dtype=torch.bfloat16).train()
    model.config.unpadded_vocab_size = VOCAB
    model.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, device=device, dtype=torch.bfloat16).requires_grad_(False)
    with torch.no_grad():
        model.lm_head.weight.normal_(0.0, HIDDEN**-0.5)
    holder: dict = {}

    def emit_hidden(cache=None, **kwargs):
        return SimpleNamespace(
            last_hidden_state=holder["hidden"], cache=cache, hidden_states=None, attentions=None, router_logits=None
        )

    model.model.forward = emit_hidden
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "inkling2_loop" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    return model, holder


def _run(forward, holder, hidden, labels, num_items) -> tuple[torch.Tensor, torch.Tensor, float, float, bool]:
    """(loss, input gradient, transient peak GiB, seconds, whether logits came back) of one forward and backward."""
    leaf = hidden.clone().requires_grad_(True)
    holder["hidden"] = leaf
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    output = forward(input_ids=labels.clamp(min=0), labels=labels, num_items_in_batch=num_items, use_cache=False)
    output.loss.backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return output.loss.detach(), leaf.grad, peak, seconds, output.logits is not None


def _check_length(model, holder, length: int, device) -> None:
    generator = torch.Generator(device=device).manual_seed(length)
    hidden = HIDDEN_SCALE * torch.randn(1, length, HIDDEN, device=device, generator=generator, dtype=torch.bfloat16)
    labels = torch.randint(0, VOCAB, (1, length), device=device, generator=generator)
    labels[torch.rand(1, length, device=device, generator=generator) < IGNORED_FRACTION] = -100
    num_items = (labels[:, 1:] != -100).sum()

    stock_forward = type(model).forward.__get__(model)
    # Warm both paths, so neither timing pays a compile.
    _run(stock_forward, holder, hidden, labels, num_items)
    _run(model, holder, hidden, labels, num_items)
    stock_loss, stock_dh, stock_peak, stock_s, _ = _run(stock_forward, holder, hidden, labels, num_items)
    fused_loss, fused_dh, fused_peak, fused_s, has_logits = _run(model, holder, hidden, labels, num_items)

    loss_rel = abs(fused_loss.item() - stock_loss.item()) / abs(stock_loss.item())
    dh_rel = max_abs_rel_err(fused_dh, stock_dh)
    dh_cos = cos_sim(fused_dh, stock_dh, label=f"dh[{length}]")
    log(
        f"  T={length}: loss {stock_loss.item():.6f} vs {fused_loss.item():.6f} (rel {loss_rel:.1e}), "
        f"dh max rel {dh_rel:.1e} cos {dh_cos:.6f}, peak {stock_peak:.2f} -> {fused_peak:.2f} GiB, "
        f"{stock_s * 1e3:.1f} -> {fused_s * 1e3:.1f} ms"
    )
    assert not has_logits, "the fused head must not materialize the logits plane"
    assert stock_loss.item() > 1.0, "premise: the head's loss is not trivially small"
    assert loss_rel < LOSS_RTOL, f"fused loss differs by {loss_rel:.2e} relative"
    assert dh_rel < DH_MAX_REL and dh_cos > DH_COS_MIN, f"input gradient differs (max rel {dh_rel:.2e}, cos {dh_cos})"
    assert fused_peak < MEMORY_RATIO_MAX * stock_peak, f"fused peak {fused_peak:.2f} GiB vs stock {stock_peak:.2f} GiB"


@gpu_test_main(min_world_size=1, prefix="test_liger_softcapped_head")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    model, holder = _mini_head(ctx.device)
    for length in LENGTHS:
        record_check(
            checks,
            f"softcapped_head[{length}]",
            lambda length=length: _check_length(model, holder, length, ctx.device),
        )
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
