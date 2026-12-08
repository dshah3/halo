#!/usr/bin/env python
"""Frozen expert GEMM outputs kept from a graphed checkpoint's forward stand in for their recompute and leave every
gradient bit-identical. Tiny Inkling-2-Mini (looped layers: one call signature replays twice per forward, so one
call's kept outputs move to a copy and back) on the EP layer with grouped GEMM, attention trainable and the experts
frozen as under attention LoRA and the row's flex attention, against the same graphs recomputing the experts, over steps with optimizer updates."""

import logging

import torch

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models import checkpoint_graphs
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.param_roles import fp32_pin_matches
from halo.models.moe.config_fields import require_expert_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
BATCH, SEQ, STEPS = 1, 64, 6


def _model(keep: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV)
    excite_messages(model)
    # The row's attention: its block mask is layout, where an additive mask is data no graph may pin.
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
    model.keep = keep
    return model


def _step(model, optimizer, step: int):
    checkpoint_graphs._KEEP_ENABLED = model.keep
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


def _check_kept_expert_outputs_leave_gradients_bitwise():
    logging.getLogger(checkpoint_graphs.__name__).setLevel(logging.INFO)
    models = [_model(keep=True), _model(keep=False)]
    assert named_ep_layers(models[0]), "the EP patch wrapped no MoE block"
    optimizers = [
        torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=0.1) for model in models
    ]
    for step in range(STEPS):
        (kept_loss, kept_grads), (loss, grads) = (_step(m, o, step) for m, o in zip(models, optimizers, strict=True))
        assert torch.equal(kept_loss, loss), f"step {step}: loss {kept_loss.item()} vs {loss.item()}"
        assert kept_grads.keys() == grads.keys() and grads, f"step {step}: trained parameters differ"
        for name, grad in grads.items():
            diff = (kept_grads[name].float() - grad.float()).abs().max().item()
            assert torch.equal(kept_grads[name], grad), f"step {step}: {name} max diff {diff}"
    kept, plain = (_graphs_of(model) for model in models)
    graphed = [[graphs.backward_graph is not None for graphs in run] for run in (kept, plain)]
    states = [(type(g.layer).__name__, g.ineligible, g.forward_graph is not None, g.eager_calls) for g in kept]
    assert graphed[0] == graphed[1], f"keeping changed which calls are graphed: {graphed}"
    assert any(graphed[0]), f"no call was graphed: {states}"
    replayed = [graphs for graphs in kept if graphs.backward_graph is not None]
    assert replayed and all(graphs.kept for graphs in replayed), "a graphed call kept no expert output"
    assert not any(graphs.kept for graphs in plain)


def test_kept_expert_outputs_leave_gradients_bitwise():
    keep = checkpoint_graphs._KEEP_ENABLED
    try:
        _check_kept_expert_outputs_leave_gradients_bitwise()
    finally:
        checkpoint_graphs._KEEP_ENABLED = keep


@gpu_test_main(exact_world_size=1, prefix="checkpoint_kept_experts", partial_state=False)
def run(ctx):
    checks = {}
    record_check(
        checks, "kept_expert_outputs_leave_gradients_bitwise", test_kept_expert_outputs_leave_gradients_bitwise
    )
    return checks


if __name__ == "__main__":
    raise SystemExit(run())
