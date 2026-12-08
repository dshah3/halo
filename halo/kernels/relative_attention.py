"""Causal FlashAttention-2 in Triton with a per-query relative bias: the score of query ``i`` and key ``j`` is
``q_i·k_j * scale + bias[i, i - j]`` while ``i - j`` is below the bias's extent, over keys from a nondecreasing first
key per query (a document start or a window edge) that a key mask leaves valid. The backward runs a key-major dK/dV
pass and a query-major dQ pass that also writes the bias gradient, each element by one program, so no atomic:
repeatable. Sized for ``mma.sync`` GPUs with 99 KiB of shared memory per block."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)

# (BLOCK_M, BLOCK_N, num_warps, num_stages) of each kernel, from a sweep at Inkling-2-Mini's heads on an RTX PRO 6000.
FORWARD_TILES = (64, 128, 8, 2)
KEY_GRAD_TILES = (16, 64, 4, 2)
QUERY_GRAD_TILES = (32, 64, 4, 2)

# Sequence-length-dependent integers stay unspecialized, so every length runs the variant compiled at warm-up.
_LENGTH_ARGS = ["length", "first_batch_stride", "valid_batch_stride", "row_stride"]


@triton.jit
def _scores(
    q, k, bias_rows, rows, cols, row_in, first, valid, n0, m0, extent, qk_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    """``[BLOCK_M, BLOCK_N]`` scores in log2 units, ``-inf`` off the mask, and the in-band element mask."""
    s = tl.dot(q, tl.trans(k)) * qk_scale
    distance = rows[:, None] - cols[None, :]
    band = (distance >= 0) & (distance < extent) & row_in[:, None]
    if n0 + BLOCK_N - 1 > m0 - extent:
        bias = tl.load(bias_rows[:, None] + distance, mask=band, other=0.0)
        s += bias.to(tl.float32) * 1.4426950408889634
    keep = (distance >= 0) & (cols[None, :] >= first[:, None]) & (valid[None, :] != 0)
    return tl.where(keep, s, float("-inf")), band


@triton.jit(do_not_specialize=_LENGTH_ARGS)
def _forward_kernel(
    Q, K, V, BIAS, FIRST, VALID, O, LSE,
    q_batch_stride, q_head_stride, q_row_stride, k_batch_stride, k_head_stride, k_row_stride,
    v_batch_stride, v_head_stride, v_row_stride, bias_batch_stride, bias_head_stride, bias_row_stride,
    o_batch_stride, o_head_stride, o_row_stride, first_batch_stride, valid_batch_stride, row_stride,
    heads, group, length, extent, qk_scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    # The longest rows first: a causal grid's last tiles carry the most keys.
    m0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BLOCK_M
    batch_head = tl.program_id(1)
    b = (batch_head // heads).to(tl.int64)
    h = (batch_head % heads).to(tl.int64)
    kv_h = h // group
    rows = m0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    row_in = rows < length
    q = tl.load(Q + b * q_batch_stride + h * q_head_stride + rows[:, None] * q_row_stride + dims[None, :],
                mask=row_in[:, None], other=0.0)  # fmt: skip
    first = tl.load(FIRST + b * first_batch_stride + rows, mask=row_in, other=length)
    k_base = K + b * k_batch_stride + kv_h * k_head_stride
    v_base = V + b * v_batch_stride + kv_h * v_head_stride
    bias_rows = BIAS + b * bias_batch_stride + h * bias_head_stride + rows * bias_row_stride
    valid_base = VALID + b * valid_batch_stride

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
    lo = tl.load(FIRST + b * first_batch_stride + m0) // BLOCK_N * BLOCK_N
    hi = tl.minimum(m0 + BLOCK_M, length)
    for n0 in range(lo, hi, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        col_in = cols < length
        k = tl.load(k_base + cols[:, None] * k_row_stride + dims[None, :], mask=col_in[:, None], other=0.0)
        v = tl.load(v_base + cols[:, None] * v_row_stride + dims[None, :], mask=col_in[:, None], other=0.0)
        valid = tl.load(valid_base + cols, mask=col_in, other=0)
        s, _ = _scores(q, k, bias_rows, rows, cols, row_in, first, valid, n0, m0, extent, qk_scale, BLOCK_M, BLOCK_N)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A row with no key in reach yet keeps a finite reference, so its zero weights stay zero, not NaN.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_ref[:, None])
        alpha = tl.exp2(m_i - m_ref)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    reached = l_i > 0
    acc = acc / tl.where(reached, l_i, 1.0)[:, None]
    lse = tl.where(reached, (m_i + tl.log2(tl.where(reached, l_i, 1.0))) * 0.6931471805599453, float("-inf"))
    tl.store(O + b * o_batch_stride + h * o_head_stride + rows[:, None] * o_row_stride + dims[None, :],
             acc.to(O.dtype.element_ty), mask=row_in[:, None])  # fmt: skip
    tl.store(LSE + batch_head * row_stride + rows, lse, mask=row_in)


@triton.jit(do_not_specialize=["length", "row_stride"])
def _delta_kernel(
    O, DO, DLSE, DELTA, o_batch_stride, o_head_stride, o_row_stride, do_batch_stride, do_head_stride, do_row_stride,
    heads, length, row_stride,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr,
):  # fmt: skip
    """``rowsum(dO·O) - dlse``: the lse's own gradient enters ``dS = P (dP - delta)`` as a shift of delta."""
    batch_head = tl.program_id(1)
    b = (batch_head // heads).to(tl.int64)
    h = (batch_head % heads).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    row_in = rows < length
    o = tl.load(O + b * o_batch_stride + h * o_head_stride + rows[:, None] * o_row_stride + dims[None, :],
                mask=row_in[:, None], other=0.0)  # fmt: skip
    do = tl.load(DO + b * do_batch_stride + h * do_head_stride + rows[:, None] * do_row_stride + dims[None, :],
                 mask=row_in[:, None], other=0.0)  # fmt: skip
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    delta -= tl.load(DLSE + batch_head * row_stride + rows, mask=row_in, other=0.0)
    tl.store(DELTA + batch_head * row_stride + rows, delta, mask=row_in)


@triton.jit
def _row_stats(LSE, DELTA, batch_head, rows, row_in, row_stride):
    """The log2 lse, ``+inf`` on a row with no key so its weights are zero, and delta."""
    lse = tl.load(LSE + batch_head * row_stride + rows, mask=row_in, other=float("-inf"))
    lse = tl.where(lse == float("-inf"), float("inf"), lse * 1.4426950408889634)
    return lse, tl.load(DELTA + batch_head * row_stride + rows, mask=row_in, other=0.0)


@triton.jit(do_not_specialize=_LENGTH_ARGS + ["end_batch_stride"])
def _key_grad_kernel(
    Q, K, V, BIAS, FIRST, VALID, DO, LSE, DELTA, QUERY_END, DK, DV,
    q_batch_stride, q_head_stride, q_row_stride, k_batch_stride, k_head_stride, k_row_stride,
    v_batch_stride, v_head_stride, v_row_stride, bias_batch_stride, bias_head_stride, bias_row_stride,
    do_batch_stride, do_head_stride, do_row_stride, dk_batch_stride, dk_head_stride, dk_row_stride,
    dv_batch_stride, dv_head_stride, dv_row_stride, first_batch_stride, valid_batch_stride, row_stride,
    end_batch_stride, heads, kv_heads, group, length, extent, qk_scale, scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    """dK and dV of one key block over every query head of its group; queries from the block's diagonal to the last
    whose first key reaches it (``QUERY_END``)."""
    n0 = tl.program_id(0) * BLOCK_N
    kv_batch_head = tl.program_id(1)
    b = (kv_batch_head // kv_heads).to(tl.int64)
    kv_h = (kv_batch_head % kv_heads).to(tl.int64)
    cols = n0 + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, HEAD_DIM)
    col_in = cols < length
    k = tl.load(K + b * k_batch_stride + kv_h * k_head_stride + cols[:, None] * k_row_stride + dims[None, :],
                mask=col_in[:, None], other=0.0)  # fmt: skip
    v = tl.load(V + b * v_batch_stride + kv_h * v_head_stride + cols[:, None] * v_row_stride + dims[None, :],
                mask=col_in[:, None], other=0.0)  # fmt: skip
    valid = tl.load(VALID + b * valid_batch_stride + cols, mask=col_in, other=0)
    dk = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
    end = tl.load(QUERY_END + b * end_batch_stride + tl.program_id(0))
    start = n0 // BLOCK_M * BLOCK_M
    for g in range(group):
        h = kv_h * group + g
        batch_head = b * heads + h
        q_base = Q + b * q_batch_stride + h * q_head_stride
        do_base = DO + b * do_batch_stride + h * do_head_stride
        bias_base = BIAS + b * bias_batch_stride + h * bias_head_stride
        for m0 in range(start, end, BLOCK_M):
            rows = m0 + tl.arange(0, BLOCK_M)
            row_in = rows < length
            q = tl.load(q_base + rows[:, None] * q_row_stride + dims[None, :], mask=row_in[:, None], other=0.0)
            do = tl.load(do_base + rows[:, None] * do_row_stride + dims[None, :], mask=row_in[:, None], other=0.0)
            first = tl.load(FIRST + b * first_batch_stride + rows, mask=row_in, other=length)
            lse, delta = _row_stats(LSE, DELTA, batch_head, rows, row_in, row_stride)
            s, _ = _scores(q, k, bias_base + rows * bias_row_stride, rows, cols, row_in, first, valid, n0, m0, extent,
                           qk_scale, BLOCK_M, BLOCK_N)  # fmt: skip
            p = tl.exp2(s - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + b * dk_batch_stride + kv_h * dk_head_stride + cols[:, None] * dk_row_stride + dims[None, :],
             (dk * scale).to(DK.dtype.element_ty), mask=col_in[:, None])  # fmt: skip
    tl.store(DV + b * dv_batch_stride + kv_h * dv_head_stride + cols[:, None] * dv_row_stride + dims[None, :],
             dv.to(DV.dtype.element_ty), mask=col_in[:, None])  # fmt: skip


@triton.jit(do_not_specialize=_LENGTH_ARGS)
def _query_grad_kernel(
    Q, K, V, BIAS, FIRST, VALID, DO, LSE, DELTA, DQ, DBIAS,
    q_batch_stride, q_head_stride, q_row_stride, k_batch_stride, k_head_stride, k_row_stride,
    v_batch_stride, v_head_stride, v_row_stride, bias_batch_stride, bias_head_stride, bias_row_stride,
    do_batch_stride, do_head_stride, do_row_stride, dq_batch_stride, dq_head_stride, dq_row_stride,
    first_batch_stride, valid_batch_stride, row_stride, heads, group, length, extent, qk_scale, scale,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BIAS_GRAD: tl.constexpr,
):  # fmt: skip
    """dQ of one query block and, with ``BIAS_GRAD``, its rows of the bias gradient: every in-band element is
    written, as zero below the first reached key block (``DBIAS`` shares the bias's strides)."""
    m0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BLOCK_M
    batch_head = tl.program_id(1)
    b = (batch_head // heads).to(tl.int64)
    h = (batch_head % heads).to(tl.int64)
    kv_h = h // group
    rows = m0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    row_in = rows < length
    q = tl.load(Q + b * q_batch_stride + h * q_head_stride + rows[:, None] * q_row_stride + dims[None, :],
                mask=row_in[:, None], other=0.0)  # fmt: skip
    do = tl.load(DO + b * do_batch_stride + h * do_head_stride + rows[:, None] * do_row_stride + dims[None, :],
                 mask=row_in[:, None], other=0.0)  # fmt: skip
    first = tl.load(FIRST + b * first_batch_stride + rows, mask=row_in, other=length)
    lse, delta = _row_stats(LSE, DELTA, batch_head, rows, row_in, row_stride)
    k_base = K + b * k_batch_stride + kv_h * k_head_stride
    v_base = V + b * v_batch_stride + kv_h * v_head_stride
    bias_offset = b * bias_batch_stride + h * bias_head_stride + rows * bias_row_stride
    valid_base = VALID + b * valid_batch_stride
    dq = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
    lo = tl.load(FIRST + b * first_batch_stride + m0) // BLOCK_N * BLOCK_N
    hi = tl.minimum(m0 + BLOCK_M, length)
    start = lo
    if BIAS_GRAD:
        # Back from ``lo`` on its block grid to the band's first key, ``m0 - extent + 1``.
        start = lo - tl.cdiv(tl.maximum(lo - (m0 - extent), 0), BLOCK_N) * BLOCK_N
    for n0 in range(start, hi, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        if n0 < lo:
            distance = rows[:, None] - cols[None, :]
            band = (distance >= 0) & (distance < extent) & row_in[:, None]
            tl.store(DBIAS + bias_offset[:, None] + distance, tl.zeros((BLOCK_M, BLOCK_N), DBIAS.dtype.element_ty),
                     mask=band)  # fmt: skip
        else:
            col_in = cols < length
            k = tl.load(k_base + cols[:, None] * k_row_stride + dims[None, :], mask=col_in[:, None], other=0.0)
            v = tl.load(v_base + cols[:, None] * v_row_stride + dims[None, :], mask=col_in[:, None], other=0.0)
            valid = tl.load(valid_base + cols, mask=col_in, other=0)
            s, band = _scores(q, k, BIAS + bias_offset, rows, cols, row_in, first, valid, n0, m0, extent, qk_scale,
                              BLOCK_M, BLOCK_N)  # fmt: skip
            p = tl.exp2(s - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
            if BIAS_GRAD:
                if n0 + BLOCK_N - 1 > m0 - extent:
                    distance = rows[:, None] - cols[None, :]
                    tl.store(DBIAS + bias_offset[:, None] + distance, ds.to(DBIAS.dtype.element_ty), mask=band)
    tl.store(DQ + b * dq_batch_stride + h * dq_head_stride + rows[:, None] * dq_row_stride + dims[None, :],
             (dq * scale).to(DQ.dtype.element_ty), mask=row_in[:, None])  # fmt: skip


def _strides(t: torch.Tensor) -> tuple[int, int, int]:
    return t.stride(0), t.stride(1), t.stride(2)


def _forward(q, k, v, bias, first, valid, scale, tiles):
    batch, heads, length, head_dim = q.shape
    block_m, block_n, warps, stages = tiles
    out = torch.empty_like(q)
    lse = torch.empty(batch, heads, length, device=q.device, dtype=torch.float32)
    _forward_kernel[(triton.cdiv(length, block_m), batch * heads)](
        q, k, v, bias, first, valid, out, lse, *_strides(q), *_strides(k), *_strides(v), *_strides(bias),
        *_strides(out), first.stride(0), valid.stride(0), length, heads, heads // k.shape[1], length, bias.shape[-1],
        scale * _LOG2E, HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out, lse


def _backward(q, k, v, bias, first, valid, out, lse, d_out, d_lse, scale, bias_grad, key_tiles, query_tiles):
    batch, heads, length, head_dim = q.shape
    kv_heads, extent, group = k.shape[1], bias.shape[-1], heads // k.shape[1]
    bounds = (first.stride(0), valid.stride(0))
    d_lse = torch.zeros_like(lse) if d_lse is None else d_lse.contiguous()
    delta = torch.empty_like(lse)
    _delta_kernel[(triton.cdiv(length, 64), batch * heads)](
        out, d_out, d_lse, delta, *_strides(out), *_strides(d_out), heads, length, length,
        HEAD_DIM=head_dim, BLOCK_M=64,
    )  # fmt: skip
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dbias = torch.empty_like(bias) if bias_grad else bias

    block_m, block_n, warps, stages = key_tiles
    # Past its block, the last query whose first key reaches each key block (``first`` is nondecreasing).
    block_ends = torch.arange(block_n - 1, length + block_n - 1, block_n, device=q.device, dtype=first.dtype)
    query_end = torch.searchsorted(first, block_ends.expand(batch, -1).contiguous(), right=True).to(torch.int32)
    _key_grad_kernel[(triton.cdiv(length, block_n), batch * kv_heads)](
        q, k, v, bias, first, valid, d_out, lse, delta, query_end, dk, dv, *_strides(q), *_strides(k), *_strides(v),
        *_strides(bias), *_strides(d_out), *_strides(dk), *_strides(dv), *bounds, length,
        query_end.stride(0), heads, kv_heads, group, length, extent, scale * _LOG2E, scale,
        HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    block_m, block_n, warps, stages = query_tiles
    _query_grad_kernel[(triton.cdiv(length, block_m), batch * heads)](
        q, k, v, bias, first, valid, d_out, lse, delta, dq, dbias, *_strides(q), *_strides(k), *_strides(v),
        *_strides(bias), *_strides(d_out), *_strides(dq), *bounds, length, heads, group, length, extent,
        scale * _LOG2E, scale, HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=block_n, BIAS_GRAD=bias_grad,
        num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return dq, dk, dv, (dbias if bias_grad else None)


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, first, valid, scale, tiles):
        out, lse = _forward(q, k, v, bias, first, valid, scale, tiles[0])
        ctx.save_for_backward(q, k, v, bias, first, valid, out, lse)
        ctx.scale, ctx.tiles = scale, tiles
        return out, lse

    @staticmethod
    def backward(ctx, d_out, d_lse):
        q, k, v, bias, first, valid, out, lse = ctx.saved_tensors
        if d_out is None:
            d_out = torch.zeros_like(out)
        if d_out.stride(-1) != 1:
            d_out = d_out.contiguous()
        grads = _backward(q, k, v, bias, first, valid, out, lse, d_out, d_lse, ctx.scale, ctx.needs_input_grad[3],
                          *ctx.tiles[1:])  # fmt: skip
        return *grads, None, None, None, None


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
    tiles: tuple[tuple[int, int, int, int], ...] = (FORWARD_TILES, KEY_GRAD_TILES, QUERY_GRAD_TILES),
) -> tuple[torch.Tensor, torch.Tensor]:
    """``query`` ``[B, H, S, D]``, ``key``/``value`` ``[B, KV, S, D]`` and ``bias`` ``[B, H, S, E]``, each with a
    unit last stride; ``first`` ``[B, S]`` int32 nondecreasing, the first key each query reaches; ``valid`` ``[B, S]``
    int32, nonzero on a key any query may reach. Returns the output ``[B, H, S, D]`` and the natural-log lse
    ``[B, H, S]`` fp32, ``-inf`` (and a zero output) on a query with no key; both are differentiable."""
    query, key, value, bias = (t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value, bias))
    return _RelativeAttention.apply(query, key, value, bias, first.contiguous(), valid.contiguous(), scale, tiles)
