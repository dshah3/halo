#!/usr/bin/env python
"""Checkpointed layer calls run without recompute, from graphs of a grad-enabled forward and its backward, leave the
loss and every gradient bit-identical to the same calls recomputed. Tiny Inkling-2-Mini (looped layers, each call
position with graphs of its own) on the EP layer with grouped GEMM and the row's flex
attention, attention trainable and experts frozen, over steps with optimizer updates; then under a plan with room for
part of the positions, which must take them in order of forward time per saved byte and leave the rest recomputed."""

import logging

import torch

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models import checkpoint_graphs
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing
from halo.models.introspection.param_roles import fp32_pin_matches
from halo.models.moe.config_fields import require_expert_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
BATCH, SEQ = 1, 64
FULL_STEPS, PARTIAL_STEPS = 7, 4


def _model(skip: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV)
    excite_messages(model)
    model.config._attn_implementation = register_inkling2_relative_flex()
    state = {name: param.detach().clone() for name, param in model.named_parameters()}
    model.to(torch.bfloat16)
    strict = {
        pin for module in model.modules() for pin in getattr(type(module), "_keep_in_fp32_modules_strict", None) or []
    }
    for name, param in model.named_parameters():
        if name in fp32_pin_matches((n for n, _ in model.named_parameters()), strict):
            param.data = state[name].float()
    apply_ep_layers(model, single_process_ep_config(require_expert_count(model.config), use_grouped_gemm=True))
    for name, param in model.named_parameters():
        param.requires_grad_("self_attn" in name)
    model.train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.skip = skip
    return model


def _step(model, optimizer, step: int):
    checkpoint_graphs._SKIP_RECOMPUTE_ENABLED = model.skip
    vocab = model.get_input_embeddings().num_embeddings
    input_ids = torch.randint(0, vocab, (BATCH, SEQ), device=DEV, generator=torch.Generator(DEV).manual_seed(step))
    optimizer.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    optimizer.step()
    return loss.detach(), grads


def _graphs_of(model):
    layer_ids = {id(module) for module in model.modules()}
    return [graphs for key, graphs in checkpoint_graphs._calls.items() if key[0] in layer_ids]


def _run_bitwise(models, optimizers, steps: range) -> int:
    """Steps both models; returns the recomputes the skipping model's steps ran, eager or from a graph."""
    recomputes = 0
    graphed_backward = checkpoint_graphs._CallGraphs.backward

    def counted_backward(self, *args):
        nonlocal recomputes
        recomputes += 1
        return graphed_backward(self, *args)

    for step in steps:
        before = RecomputeScope.recomputes
        checkpoint_graphs._CallGraphs.backward = counted_backward
        try:
            (skip_loss, skip_grads) = _step(models[0], optimizers[0], step)
        finally:
            checkpoint_graphs._CallGraphs.backward = graphed_backward
        recomputes += RecomputeScope.recomputes - before
        (loss, grads) = _step(models[1], optimizers[1], step)
        assert torch.equal(skip_loss, loss), f"step {step}: loss {skip_loss.item()} vs {loss.item()}"
        assert skip_grads.keys() == grads.keys() and grads, f"step {step}: trained parameters differ"
        for name, grad in grads.items():
            diff = (skip_grads[name].float() - grad.float()).abs().max().item()
            assert torch.equal(skip_grads[name], grad), f"step {step}: {name} max diff {diff}"
    return recomputes


def _replan(fill_share: float, skipping) -> dict:
    """A fresh plan with room for ``fill_share`` of the skipping model's saved bytes over the current peak; returns
    each planned signature's positions, before any capture trims them."""
    wanted = sum(graphs.saved_bytes * graphs.calls_per_forward for graphs in skipping)
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    peak = checkpoint_graphs._note_peak()
    checkpoint_graphs._SKIP_MEMORY_MARGIN = int(total - peak - fill_share * wanted)
    for graphs in checkpoint_graphs._calls.values():
        graphs.uncheckpointed.clear()
    checkpoint_graphs._plan_uncheckpointed_calls()
    return {
        graphs: graphs.uncheckpointed_limit
        for graphs in checkpoint_graphs._calls.values()
        if graphs.forward_events is not None and graphs.saved_bytes
    }


def _check_skipped_recompute_leaves_gradients_bitwise():
    logging.getLogger(checkpoint_graphs.__name__).setLevel(logging.INFO)
    models = [_model(skip=True), _model(skip=False)]
    assert named_ep_layers(models[0]), "the EP patch wrapped no MoE block"
    optimizers = [
        torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=0.1) for model in models
    ]
    _run_bitwise(models, optimizers, range(FULL_STEPS))
    skipping = [graphs for graphs in _graphs_of(models[0]) if graphs.backward_graph is not None]
    assert skipping, "no call was graphed"
    positions = [(len(graphs.uncheckpointed), graphs.calls_per_forward) for graphs in skipping]
    assert all(taken == calls for taken, calls in positions), f"the full plan left positions recomputed: {positions}"
    assert _run_bitwise(models, optimizers, range(FULL_STEPS, FULL_STEPS + 1)) == 0, "a skipped call recomputed"

    planned = _replan(0.5, skipping)
    recomputes = _run_bitwise(models, optimizers, range(FULL_STEPS + 1, FULL_STEPS + 1 + PARTIAL_STEPS))
    taken = [len(graphs.uncheckpointed) for graphs in skipping]
    assert 0 < sum(taken) < sum(graphs.calls_per_forward for graphs in skipping), f"partial plan took {taken}"
    assert recomputes > 0, "the partial plan recomputed nothing"
    assert all(len(graphs.uncheckpointed) <= planned[graphs] for graphs in skipping), "a capture went past the plan"
    # A signature takes all its positions before a lower-ranked one takes any.
    ranked = sorted(planned, key=checkpoint_graphs._CallGraphs.ms_per_byte, reverse=True)
    full = [planned[graphs] == graphs.calls_per_forward for graphs in ranked]
    first_short = full.index(False)
    assert not any(planned[graphs] for graphs in ranked[first_short + 1 :]), "the plan went out of rank order"


def test_skipped_recompute_leaves_gradients_bitwise():
    saved = checkpoint_graphs._SKIP_RECOMPUTE_ENABLED, checkpoint_graphs._SKIP_MEMORY_MARGIN
    try:
        _check_skipped_recompute_leaves_gradients_bitwise()
    finally:
        checkpoint_graphs._SKIP_RECOMPUTE_ENABLED, checkpoint_graphs._SKIP_MEMORY_MARGIN = saved


@gpu_test_main(exact_world_size=1, prefix="checkpoint_skip_recompute", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "skipped_recompute_leaves_gradients_bitwise", test_skipped_recompute_leaves_gradients_bitwise)
    return checks


if __name__ == "__main__":
    raise SystemExit(run())
