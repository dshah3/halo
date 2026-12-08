"""Triton kernels for Inkling-2-Mini's message gate ``(1 - tanh(f)) * hidden + tanh(m) * message``: the concatenated
unweighted RMS norms of hidden and message the gate projections read, and the gated mix, each one launch per direction
where the eager forms make a pass over fp32 rows per elementwise op. Both read hidden and message: a shared
:class:`InputGradients` hands the mix's input gradients to the norms' backward, which adds them in its own store
instead of autograd adding them in two more passes. One program per row, no atomic: repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 1024
# Elements one mix program covers.
_MIX_BLOCK = 1024


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


@triton.jit
def _inverse_rms(x_ptr, base, hidden, eps, BLOCK: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    return tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)


@triton.jit
def _norm_pair_fwd_kernel(first_ptr, second_ptr, out_ptr, hidden, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    x_ptr = first_ptr if half == 0 else second_ptr
    base = row * hidden
    rstd = _inverse_rms(x_ptr, base, hidden, eps, BLOCK)
    out_base = row * 2 * hidden + half * hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_base + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _norm_pair_bwd_kernel(
    first_ptr, second_ptr, grad_ptr, dfirst_ptr, dsecond_ptr, add_first_ptr, add_second_ptr, hidden, eps,
    BLOCK: tl.constexpr, ADD: tl.constexpr,
):  # fmt: skip
    # With y = r * x and r = rsqrt(mean(x^2) + eps): dx = r * dy - x * r^3 * mean(dy * x).
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    x_ptr = first_ptr if half == 0 else second_ptr
    dx_ptr = dfirst_ptr if half == 0 else dsecond_ptr
    add_ptr = add_first_ptr if half == 0 else add_second_ptr
    base = row * hidden
    grad_base = row * 2 * hidden + half * hidden
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        squares += x * x
        dot += grad * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = (grad * rstd - x * coefficient).to(dx_ptr.dtype.element_ty)
        if ADD:
            # Rounded first, as autograd adds the two stored gradients.
            dx = (dx.to(tl.float32) + tl.load(add_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)).to(
                dx_ptr.dtype.element_ty
            )
        tl.store(dx_ptr + base + cols, dx, mask=in_col)


@triton.jit
def _mix_fwd_kernel(hidden_ptr, message_ptr, forget_ptr, gain_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    hidden = tl.load(hidden_ptr + offsets, mask=mask).to(tl.float32)
    message = tl.load(message_ptr + offsets, mask=mask).to(tl.float32)
    forget = tanh(tl.load(forget_ptr + offsets, mask=mask).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + offsets, mask=mask).to(tl.float32))
    tl.store(out_ptr + offsets, (1 - forget) * hidden + gain * message, mask=mask)


@triton.jit
def _mix_bwd_kernel(
    hidden_ptr, message_ptr, forget_ptr, gain_ptr, grad_ptr, dhidden_ptr, dmessage_ptr, dforget_ptr, dgain_ptr, n,
    BLOCK: tl.constexpr,
):  # fmt: skip
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    hidden = tl.load(hidden_ptr + offsets, mask=mask).to(tl.float32)
    message = tl.load(message_ptr + offsets, mask=mask).to(tl.float32)
    forget = tanh(tl.load(forget_ptr + offsets, mask=mask).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + offsets, mask=mask).to(tl.float32))
    grad = tl.load(grad_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(dhidden_ptr + offsets, ((1 - forget) * grad).to(dhidden_ptr.dtype.element_ty), mask=mask)
    tl.store(dmessage_ptr + offsets, (gain * grad).to(dmessage_ptr.dtype.element_ty), mask=mask)
    dforget = -grad * hidden * (1 - forget * forget)
    tl.store(dforget_ptr + offsets, dforget.to(dforget_ptr.dtype.element_ty), mask=mask)
    tl.store(dgain_ptr + offsets, (grad * message * (1 - gain * gain)).to(dgain_ptr.dtype.element_ty), mask=mask)


class InputGradients:
    """The mix's gradients to hidden and message, from its backward to the norms' backward, which runs after it."""

    __slots__ = ("hidden", "message")

    def __init__(self):
        self.hidden: torch.Tensor | None = None
        self.message: torch.Tensor | None = None


class _NormalizedPair(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, first: torch.Tensor, second: torch.Tensor, eps: float, dtype: torch.dtype, shared: InputGradients | None
    ) -> torch.Tensor:
        hidden = first.shape[-1]
        rows = first.numel() // hidden
        out = torch.empty(*first.shape[:-1], 2 * hidden, device=first.device, dtype=dtype)
        _norm_pair_fwd_kernel[(rows, 2)](first, second, out, hidden, eps, BLOCK=_block(hidden))
        ctx.save_for_backward(first, second)
        ctx.eps, ctx.shared = eps, shared
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        first, second = ctx.saved_tensors
        hidden = first.shape[-1]
        dfirst, dsecond = torch.empty_like(first), torch.empty_like(second)
        shared = ctx.shared
        add = shared is not None and shared.hidden is not None
        _norm_pair_bwd_kernel[(first.numel() // hidden, 2)](
            first, second, grad_out.contiguous(), dfirst, dsecond, shared.hidden if add else dfirst,
            shared.message if add else dsecond, hidden, ctx.eps, BLOCK=_block(hidden), ADD=add,
        )  # fmt: skip
        if add:
            shared.hidden = shared.message = None
        return dfirst, dsecond, None, None, None


class _GatedMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        forget: torch.Tensor,
        gain: torch.Tensor,
        shared: InputGradients | None,
    ) -> torch.Tensor:
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        n = out.numel()
        _mix_fwd_kernel[(triton.cdiv(n, _MIX_BLOCK),)](hidden, message, forget, gain, out, n, BLOCK=_MIX_BLOCK)
        ctx.save_for_backward(hidden, message, forget, gain)
        ctx.shared = shared
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden, message, forget, gain = ctx.saved_tensors
        grads = [torch.empty_like(tensor) for tensor in (hidden, message, forget, gain)]
        n = hidden.numel()
        _mix_bwd_kernel[(triton.cdiv(n, _MIX_BLOCK),)](
            hidden, message, forget, gain, grad_out.contiguous(), *grads, n, BLOCK=_MIX_BLOCK
        )
        if ctx.shared is not None:
            ctx.shared.hidden, ctx.shared.message = grads[0], grads[1]
            return None, None, grads[2], grads[3], None
        return (*grads, None)


def normalized_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    shared: InputGradients | None = None,
) -> torch.Tensor:
    """``cat([norm(first), norm(second)], -1).to(dtype)`` for two same-shape ``[..., hidden]`` tensors, ``norm`` the
    unweighted fp32 RMS norm with ``eps``. CUDA only; each gradient keeps its input's dtype. With ``shared``, the
    gradients include those a :func:`gated_message_mix` of the same two tensors left there."""
    if first.shape != second.shape:
        raise ValueError(f"normalized_pair takes two tensors of one shape, got {first.shape} and {second.shape}")
    return _NormalizedPair.apply(first.contiguous(), second.contiguous(), eps, dtype, shared)


def gated_message_mix(
    hidden: torch.Tensor,
    message: torch.Tensor,
    forget: torch.Tensor,
    gain: torch.Tensor,
    shared: InputGradients | None = None,
) -> torch.Tensor:
    """fp32 ``(1 - tanh(forget)) * hidden + tanh(gain) * message`` over four same-shape tensors. CUDA only; each
    gradient keeps its input's dtype. With ``shared``, the gradients to hidden and message go there, for the
    :func:`normalized_pair` that computed ``forget`` and ``gain`` from the same two tensors."""
    if not hidden.shape == message.shape == forget.shape == gain.shape:
        raise ValueError(
            f"gated_message_mix takes four tensors of one shape, got {hidden.shape}, {message.shape}, "
            f"{forget.shape} and {gain.shape}"
        )
    return _GatedMix.apply(hidden.contiguous(), message.contiguous(), forget.contiguous(), gain.contiguous(), shared)
