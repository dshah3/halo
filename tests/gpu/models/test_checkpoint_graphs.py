#!/usr/bin/env python
"""Reentrant checkpointed layer calls replayed from CUDA graphs match the uncheckpointed eager layer bit for bit:
outputs, input gradients and parameter gradients accumulated over a layer called twice per step, through optimizer
updates between steps, and after the integer layout input changes, which must send the call back to eager. The frozen
projection's output is kept from the forward for the recompute; the second call's replay moves the first's out. Two
layers, the later captured one replaying between the other's two calls, with several forwards outstanding before the
backward."""

import functools

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models import checkpoint_graphs
from halo.models.gradient_checkpointing import RecomputeScope, keep_or_replay, scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
HIDDEN, TOKENS = 64, 48
_CACHE_ATTR = "_test_shift_cache"


class _Layer(GradientCheckpointingLayer):
    """A frozen projection with a trainable low-rank update, reading its positions through a cache set on the
    position tensor, as attention masks are."""

    def __init__(self):
        super().__init__()
        self.base = nn.Linear(HIDDEN, HIDDEN, bias=False).requires_grad_(False)
        self.lora_a = nn.Parameter(torch.randn(HIDDEN, 4) * 0.1)
        self.lora_b = nn.Parameter(torch.randn(4, HIDDEN) * 0.1)

    def forward(self, hidden, state, position_ids=None):
        order = getattr(position_ids, _CACHE_ATTR, None)
        if order is None:
            order = torch.argsort(position_ids[0], stable=True)
            setattr(position_ids, _CACHE_ATTR, order)
        mixed = hidden[:, order] + state.sum(-2).to(hidden.dtype)
        base = keep_or_replay(self, "base", mixed, lambda: self.base(mixed), lambda grad: grad @ self.base.weight)
        out = base + mixed @ self.lora_a @ self.lora_b
        return torch.tanh(out) + hidden


def _layer_pair(seed: int = 0):
    torch.manual_seed(seed)
    graphed = _Layer().to(DEV)
    reference = _Layer().to(DEV)
    reference.load_state_dict(graphed.state_dict())
    graphed.gradient_checkpointing = True
    graphed._gradient_checkpointing_func = scoped_checkpoint_func(
        functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=True)
    )
    graphed.train()
    reference.train()
    return graphed, reference


def _step(layer, hidden, state, positions):
    first = layer(hidden, state, position_ids=positions)
    second = layer(first, state, position_ids=positions)
    loss = (second.float() ** 2).mean()
    loss.backward()
    return second.detach(), hidden.grad.clone(), state.grad.clone()


def _inputs(step: int, positions: torch.Tensor):
    generator = torch.Generator(device=DEV).manual_seed(step)
    hidden = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    state = torch.randn(1, TOKENS, 3, HIDDEN, device=DEV, generator=generator).requires_grad_()
    # A fresh tensor each step with equal values, as a dataloader hands over.
    return hidden, state, positions.clone()


def _run_steps(positions_per_step):
    graphed, reference = _layer_pair()
    optimizers = [torch.optim.SGD([layer.lora_a, layer.lora_b], lr=0.5) for layer in (graphed, reference)]
    for step, positions in enumerate(positions_per_step):
        results = []
        for layer, optimizer in zip((graphed, reference), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            results.append((*_step(layer, *_inputs(step, positions)), layer.lora_a.grad.clone(), layer.lora_b.grad))
            optimizer.step()
        for got, want in zip(*results, strict=True):
            assert torch.equal(got, want), f"step {step}: max diff {(got - want).abs().max().item()}"
    return graphed


def test_replayed_calls_match_the_eager_layer_bitwise():
    positions = torch.arange(TOKENS, device=DEV).flip(0).unsqueeze(0)
    graphed = _run_steps([positions] * 6)
    captured = [graphs for key, graphs in checkpoint_graphs._calls.items() if key[0] == id(graphed)]
    assert captured and all(graphs.backward_graph is not None for graphs in captured), "no call was graphed"
    assert all(graphs.kept and graphs.calls_per_forward == 2 for graphs in captured), "no output was kept"


def _two_layer_step(layers, hidden, states, positions):
    """Three outstanding calls on two layers, the first layer's two calls reading different states of one layout."""
    first = layers[0](hidden, states[0], position_ids=positions)
    second = layers[1](first, states[1], position_ids=positions)
    third = layers[0](second, states[1], position_ids=positions)
    ((third.float() ** 2).mean()).backward()
    return [third.detach(), hidden.grad.clone(), *(state.grad.clone() for state in states)]


def _two_layer_inputs(step: int, positions: torch.Tensor):
    hidden, state, positions = _inputs(step, positions)
    other = (state.detach().flip(1) * 2).requires_grad_()
    return hidden, [state, other], positions


def _run_two_layer_steps(steps: int):
    """Returns the graphed layers and the eager recomputes their last step ran."""
    pairs = [_layer_pair(seed) for seed in (1, 2)]
    sides = [[pair[side] for pair in pairs] for side in (0, 1)]
    optimizers = [
        torch.optim.SGD([param for layer in layers for param in (layer.lora_a, layer.lora_b)], lr=0.5)
        for layers in sides
    ]
    positions = torch.arange(TOKENS, device=DEV).flip(0).unsqueeze(0)
    for step in range(steps):
        results, recomputes = [], RecomputeScope.recomputes
        for layers, optimizer in zip(sides, optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            outputs = _two_layer_step(layers, *_two_layer_inputs(step, positions))
            outputs += [param.grad.clone() for layer in layers for param in (layer.lora_a, layer.lora_b)]
            results.append(outputs)
            optimizer.step()
            recomputes = RecomputeScope.recomputes - recomputes if layers is sides[0] else recomputes
        for got, want in zip(*results, strict=True):
            assert torch.equal(got, want), f"step {step}: max diff {(got - want).abs().max().item()}"
    return sides[0], recomputes


def test_two_layers_with_kept_outputs_match_the_eager_layers_bitwise():
    layers, recomputes = _run_two_layer_steps(6)
    assert recomputes == 0, f"the last step recomputed {recomputes} calls eagerly"
    ids = {id(layer) for layer in layers}
    captured = [graphs for key, graphs in checkpoint_graphs._calls.items() if key[0] in ids]
    assert len(captured) == 2 and all(graphs.backward_graph is not None for graphs in captured), "a layer stayed eager"


def test_a_changed_layout_runs_eager_and_stays_exact():
    first = torch.arange(TOKENS, device=DEV).flip(0).unsqueeze(0)
    second = torch.arange(TOKENS, device=DEV).roll(5).unsqueeze(0)
    _run_steps([first] * 4 + [second, second, first])


@gpu_test_main(exact_world_size=1, prefix="checkpoint_graphs", partial_state=False)
def run(ctx):
    checks = {}
    record_check(
        checks, "replayed_calls_match_the_eager_layer_bitwise", test_replayed_calls_match_the_eager_layer_bitwise
    )
    record_check(
        checks, "a_changed_layout_runs_eager_and_stays_exact", test_a_changed_layout_runs_eager_and_stays_exact
    )
    record_check(
        checks,
        "two_layers_with_kept_outputs_match_the_eager_layers_bitwise",
        test_two_layers_with_kept_outputs_match_the_eager_layers_bitwise,
    )

    return checks


if __name__ == "__main__":
    raise SystemExit(run())
