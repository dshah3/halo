"""Inkling 2's block attention residual as one Triton launch per direction: each token's learned queries attend over its
RMS-normalized block states and the partial block, softmax over the blocks. The eager form stacks the states, casts
them to fp32 and normalizes them into fp32 copies the backward keeps; here a token's program streams the hidden axis
twice from the inputs as they are, so the graph holds only the inputs. The output is queries-major, so each query's
slice is contiguous for the per-query kernels it feeds. One program per token, no atomic: repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements of one program's ``[blocks, queries, columns]`` products.
_TILE = 4096
# Block lanes are padded to at least this many, so every layer of a model shares one compiled variant.
_MIN_BLOCK_LANES = 8


@triton.jit
def _load_states(blocks, partial, token, lane, cols, in_col, count, block_token_stride, block_stride, partial_stride):
    # Lanes below ``count`` read the finished blocks, lane ``count`` the partial block, the rest stay zero.
    finished = tl.load(
        blocks + token * block_token_stride + lane[:, None] * block_stride + cols[None, :],
        mask=(lane[:, None] < count) & in_col[None, :],
        other=0.0,
    ).to(tl.float32)
    current = tl.load(
        partial + token * partial_stride + lane[:, None] * 0 + cols[None, :],
        mask=(lane[:, None] == count) & in_col[None, :],
        other=0.0,
    ).to(tl.float32)
    return finished + current


@triton.jit
def _softmax_over_blocks(squares, dots, lane, count, hidden, scale, eps):
    rstd = tl.rsqrt(squares / hidden + eps)
    logits = tl.where(lane[:, None] <= count, dots * rstd[:, None] * scale, float("-inf"))
    exp = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    return rstd, exp / tl.sum(exp, axis=0)[None, :]


@triton.jit(do_not_specialize=["count"])
def _forward_kernel(
    blocks, partial, queries, out, count, hidden, block_token_stride, block_stride, partial_stride, out_token_stride,
    out_query_stride, scale, eps, num_queries, LANES: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    query = tl.arange(0, QUERIES)
    squares = tl.zeros((LANES,), dtype=tl.float32)
    dots = tl.zeros((LANES, QUERIES), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(blocks, partial, token, lane, cols, in_col, count, block_token_stride, block_stride,
                         partial_stride)  # fmt: skip
        q = tl.load(queries + query[:, None] * hidden + cols[None, :],
                    mask=(query[:, None] < num_queries) & in_col[None, :], other=0.0)  # fmt: skip
        squares += tl.sum(x * x, axis=1)
        dots += tl.sum(x[:, None, :] * q[None, :, :], axis=2)
    rstd, weights = _softmax_over_blocks(squares, dots, lane, count, hidden, scale, eps)
    mix = weights * rstd[:, None]
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(blocks, partial, token, lane, cols, in_col, count, block_token_stride, block_stride,
                         partial_stride)  # fmt: skip
        mixed = tl.sum(mix[:, :, None] * x[:, None, :], axis=0)
        tl.store(out + token * out_token_stride + query[:, None] * out_query_stride + cols[None, :], mixed,
                 mask=(query[:, None] < num_queries) & in_col[None, :])  # fmt: skip


@triton.jit(do_not_specialize=["count"])
def _backward_kernel(
    blocks, partial, queries, grad_out, grad_blocks, grad_partial, query_mix, count, hidden, block_token_stride,
    block_stride, partial_stride, grad_token_stride, grad_query_stride, scale, eps, num_queries, LANES: tl.constexpr,
    QUERIES: tl.constexpr, BLOCK: tl.constexpr, QUERY_GRAD: tl.constexpr,
):  # fmt: skip
    # With y_j = r_j x_j, s_jq = scale y_j.q_q, w = softmax_j(s) and out_q = sum_j w_jq y_j:
    # dy_j = sum_q w_jq g_q + scale ds_jq q_q, ds = w (dw - sum_j w dw), dw_jq = r_j g_q.x_j, and the norm's
    # dx_j = r_j dy_j - r_j^3 x_j (dy_j.x_j) / hidden, where dy_j.x_j needs only the first pass's dot products.
    token = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    query = tl.arange(0, QUERIES)
    in_query = query[:, None] < num_queries
    squares = tl.zeros((LANES,), dtype=tl.float32)
    dots = tl.zeros((LANES, QUERIES), dtype=tl.float32)
    grad_dots = tl.zeros((LANES, QUERIES), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(blocks, partial, token, lane, cols, in_col, count, block_token_stride, block_stride,
                         partial_stride)  # fmt: skip
        q = tl.load(queries + query[:, None] * hidden + cols[None, :], mask=in_query & in_col[None, :], other=0.0)
        g = tl.load(grad_out + token * grad_token_stride + query[:, None] * grad_query_stride + cols[None, :],
                    mask=in_query & in_col[None, :], other=0.0).to(tl.float32)  # fmt: skip
        squares += tl.sum(x * x, axis=1)
        dots += tl.sum(x[:, None, :] * q[None, :, :], axis=2)
        grad_dots += tl.sum(x[:, None, :] * g[None, :, :], axis=2)
    rstd, weights = _softmax_over_blocks(squares, dots, lane, count, hidden, scale, eps)
    grad_weights = grad_dots * rstd[:, None]
    grad_logits = weights * (grad_weights - tl.sum(weights * grad_weights, axis=0)[None, :]) * scale
    correction = rstd * rstd * rstd * tl.sum(weights * grad_dots + grad_logits * dots, axis=1) / hidden
    if QUERY_GRAD:
        tl.store(query_mix + (token * LANES + lane[:, None]) * QUERIES + query[None, :], grad_logits * rstd[:, None])
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(blocks, partial, token, lane, cols, in_col, count, block_token_stride, block_stride,
                         partial_stride)  # fmt: skip
        q = tl.load(queries + query[:, None] * hidden + cols[None, :], mask=in_query & in_col[None, :], other=0.0)
        g = tl.load(grad_out + token * grad_token_stride + query[:, None] * grad_query_stride + cols[None, :],
                    mask=in_query & in_col[None, :], other=0.0).to(tl.float32)  # fmt: skip
        grad_states = tl.sum(weights[:, :, None] * g[None, :, :] + grad_logits[:, :, None] * q[None, :, :], axis=1)
        dx = rstd[:, None] * grad_states - correction[:, None] * x
        tl.store(grad_blocks + (token * count + lane[:, None]) * hidden + cols[None, :],
                 dx.to(grad_blocks.dtype.element_ty), mask=(lane[:, None] < count) & in_col[None, :])  # fmt: skip
        tl.store(grad_partial + token * hidden + lane[:, None] * 0 + cols[None, :],
                 dx.to(grad_partial.dtype.element_ty), mask=(lane[:, None] == count) & in_col[None, :])  # fmt: skip


def _layout(count: int, num_queries: int, hidden: int) -> dict:
    lanes = max(_MIN_BLOCK_LANES, triton.next_power_of_2(count + 1))
    queries = triton.next_power_of_2(num_queries)
    block = max(16, min(triton.next_power_of_2(hidden), _TILE // (lanes * queries)))
    return {"LANES": lanes, "QUERIES": queries, "BLOCK": block}


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
        tokens, count, hidden = blocks.shape
        num_queries = queries.shape[0]
        out = torch.empty(num_queries, tokens, hidden, device=blocks.device, dtype=torch.float32)
        _forward_kernel[(tokens,)](
            blocks, partial, queries, out, count, hidden, blocks.stride(0), blocks.stride(1), partial.stride(0),
            out.stride(1), out.stride(0), hidden**-0.5, eps, num_queries, **_layout(count, num_queries, hidden),
        )  # fmt: skip
        ctx.save_for_backward(blocks, partial, queries)
        ctx.eps = eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks, partial, queries = ctx.saved_tensors
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        tokens, count, hidden = blocks.shape
        num_queries = queries.shape[0]
        layout = _layout(count, num_queries, hidden)
        query_grad = ctx.needs_input_grad[2]
        grad_blocks = torch.empty(blocks.shape, device=blocks.device, dtype=blocks.dtype)
        grad_partial = torch.empty(partial.shape, device=partial.device, dtype=partial.dtype)
        query_mix = (
            torch.empty(tokens, layout["LANES"], layout["QUERIES"], device=blocks.device, dtype=torch.float32)
            if query_grad
            else grad_partial
        )
        _backward_kernel[(tokens,)](
            blocks, partial, queries, grad_out, grad_blocks, grad_partial, query_mix, count, hidden, blocks.stride(0),
            blocks.stride(1), partial.stride(0), grad_out.stride(1), grad_out.stride(0), hidden**-0.5, ctx.eps,
            num_queries, QUERY_GRAD=query_grad, **layout,
        )  # fmt: skip
        grad_queries = None
        if query_grad:
            # d q_q = sum over tokens and blocks of (scale ds_jq r_j) x_j.
            query_mix = query_mix[:, :, :num_queries]
            grad_queries = torch.einsum("tjq,tjh->qh", query_mix[:, :count], blocks.float())
            grad_queries += query_mix[:, count].T @ partial.float()
        return grad_blocks, grad_partial, grad_queries, None


def block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """fp32 ``[..., queries, hidden]``, each query's ``[..., hidden]`` slice contiguous: for ``[..., blocks, hidden]``
    ``block_states``, ``[..., hidden]`` ``partial_block_states`` and fp32 ``[queries, hidden]`` ``queries``, each query's
    softmax over the ``hidden**-0.5``-scaled dot products with the RMS-normalized (``eps``) states, mixing those states.
    CUDA only; the gradients keep each input's dtype."""
    *lead, count, hidden = block_states.shape
    partial = partial_block_states.reshape(-1, hidden)
    blocks = block_states.reshape(partial.shape[0], count, hidden)
    if blocks.stride(-1) != 1:
        blocks = blocks.contiguous()
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    out = _BlockAttentionResidual.apply(blocks, partial, queries.float().contiguous(), eps)
    return out.view(queries.shape[0], *lead, hidden).movedim(0, -2)
