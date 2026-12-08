#!/usr/bin/env python
"""Inkling 2's block attention residual and Inkling-2-Mini's message reader on CUDA, where one Triton kernel per
direction replaces the eager stack: forward and input gradients match upstream's residual, which transformers 5.24 runs
as the eager attention, at Inkling-2-Small's width over eight finished blocks and 8,192 tokens, peaking no higher; at
Mini's width, the message reader over a sliced block tensor, a residual with no finished block, and a trained query.
Each query's output is contiguous, as the per-query kernels it feeds would copy it otherwise."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
SMALL_HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
MINI_HIDDEN, MINI_TOKENS = 2304, 1024


def _scored(forward, block_states, partial, probe, trained=()):
    """``(outputs, gradients of the inputs and of ``trained``, seconds, peak GiB above the inputs)`` of one forward
    and backward."""
    leaves = (block_states, partial, *trained)
    for leaf in leaves:
        leaf.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = forward(block_states, partial)
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), tuple(leaf.grad.float().clone() for leaf in leaves), seconds, peak


def _compare(label, upstream_forward, toolkit_forward, block_states, partial, probe, trained=()):
    runs = {}
    for name, forward in (("upstream", upstream_forward), ("toolkit", toolkit_forward)):
        _scored(forward, block_states, partial, probe, trained)
        runs[name] = _scored(forward, block_states, partial, probe, trained)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {label} fwd+bwd: upstream {upstream[2] * 1e3:.2f} ms / {upstream[3]:.2f} GiB peak, "
        f"toolkit {toolkit[2] * 1e3:.2f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    for name, got, want in zip(
        ("block_states", "partial", "query")[: len(leaves := toolkit[1])], leaves, upstream[1], strict=True
    ):
        # A bf16 gradient rounds the two fp32 sums to neighbouring values.
        loose = name == "query" or (name == "block_states" and block_states.dtype == torch.bfloat16)
        loose = loose or (name == "partial" and partial.dtype == torch.bfloat16)
        tolerance = {"rtol": 1e-2, "atol": 2e-2} if loose else {"rtol": 1e-4, "atol": 1e-4}
        torch.testing.assert_close(got, want, **tolerance, msg=lambda m, n=name: f"{label} d{n}: {m}")
    # A trained query's gradient reads fp32 copies of the states, as upstream's backward does.
    assert trained or toolkit[3] <= upstream[3], (
        f"{label}: the toolkit peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"
    )


def _block_residual(hidden: int, num_queries: int, seed: int) -> Inkling2BlockAttentionResidual:
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0, generator=torch.Generator(device=DEV).manual_seed(seed))
    return module


def check_block_residual(num_queries: int, blocks: int, hidden: int, tokens: int, trained: bool) -> None:
    module = _block_residual(hidden, num_queries, seed=num_queries + blocks)
    module.query.requires_grad_(trained)
    generator = torch.Generator(device=DEV).manual_seed(blocks)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, tokens, hidden, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, tokens, hidden, device=DEV, generator=generator)
    _compare(
        f"block residual, {num_queries} queries, {blocks} blocks, {tokens:,} tokens, trained query {trained}",
        lambda states, part: torch.stack(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(module, states, part)),
        lambda states, part: torch.stack(_block_attention_residual_forward(module, states, part)),
        block_states,
        partial,
        probe,
        (module.query,) if trained else (),
    )


def test_message_reader_over_a_slice() -> None:
    """The decoder reads the previous pass's blocks as a slice of its block tensor, in the run dtype, as is the partial
    block."""
    config = SimpleNamespace(
        hidden_size=MINI_HIDDEN, loop_layer_index_start=6, loop_layer_index_end=18, _attn_implementation="eager"
    )
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(7)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    all_blocks = torch.randn(
        1, MINI_TOKENS, 4, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(
        1, MINI_TOKENS, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    probe = torch.randn(1, MINI_TOKENS, 4, MINI_HIDDEN, device=DEV, generator=generator)

    def run(forward):
        return lambda blocks, part: forward(module, blocks[..., 2:, :], part, 5)

    _compare(
        "message reader, 4 queries over 2 sliced blocks",
        run(UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD),
        run(_message_attention_residual_forward),
        all_blocks,
        partial,
        probe,
    )


def test_small_width_eight_blocks():
    for num_queries in (1, 3):
        check_block_residual(num_queries, BLOCKS, SMALL_HIDDEN, TOKENS, trained=False)


def test_mini_width_no_and_three_blocks():
    for blocks in (0, 3):
        check_block_residual(1, blocks, MINI_HIDDEN, MINI_TOKENS, trained=False)


def test_mini_width_trained_query():
    check_block_residual(2, 3, MINI_HIDDEN, MINI_TOKENS, trained=True)


def test_query_outputs_are_contiguous():
    module = _block_residual(MINI_HIDDEN, 3, seed=0)
    block_states = torch.randn(1, MINI_TOKENS, 2, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16)
    partial = torch.randn(1, MINI_TOKENS, MINI_HIDDEN, device=DEV)
    outputs = _block_attention_residual_forward(module, block_states, partial)
    assert all(output.is_contiguous() for output in outputs), [output.stride() for output in outputs]


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "small_width_eight_blocks", test_small_width_eight_blocks)
    record_check(checks, "mini_message_reader", test_message_reader_over_a_slice)
    record_check(checks, "mini_no_and_three_blocks", test_mini_width_no_and_three_blocks)
    record_check(checks, "mini_trained_query", test_mini_width_trained_query)
    record_check(checks, "query_outputs_contiguous", test_query_outputs_are_contiguous)
    return {"checks": checks}


if __name__ == "__main__":
    run()
