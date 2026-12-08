"""Triton kernels for a short causal depthwise convolution with its residual, ``((conv(x) + x) / sqrt(taps + 1))``
rounded to ``x``'s dtype, the convolution in fp32: one launch per direction where the eager form makes a pass over an
fp32 copy per op. Each tap sum runs in the CUDA ``causal_conv1d`` kernels' order as fused multiply-adds, and the
scale is the reciprocal multiply torch makes of a division by a Python scalar, so outputs and input gradients match
that eager form bitwise. Frozen weights only: the backward returns no weight gradient."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's [tokens, channels] tile.
_ROWS = 32
_BLOCK = 128


@triton.jit(do_not_specialize=["n_rows", "seq_len"])
def _short_convolution_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, n_rows, seq_len, width, inv_scale,
    TAPS: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < width
    position = rows % seq_len
    acc = tl.zeros((ROWS, BLOCK), tl.float32)
    # Tap w reads the token TAPS - 1 - w back; the last read is the token itself, the residual.
    for tap in tl.static_range(TAPS):
        lag = TAPS - 1 - tap
        weight = tl.load(weight_ptr + cols * TAPS + tap, mask=in_col, other=0.0).to(tl.float32)
        valid = (rows < n_rows) & (position >= lag)
        x = tl.load(x_ptr + (rows - lag)[:, None] * width + cols[None, :], mask=valid[:, None] & in_col[None, :],
                    other=0.0).to(tl.float32)  # fmt: skip
        acc = tl.fma(weight[None, :], x, acc)
    out = (acc + x) * inv_scale
    mask = (rows < n_rows)[:, None] & in_col[None, :]
    tl.store(out_ptr + rows[:, None] * width + cols[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "seq_len"])
def _short_convolution_bwd_kernel(
    grad_ptr, weight_ptr, dx_ptr, n_rows, seq_len, width, inv_scale,
    TAPS: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # dx_t = d_t + sum_w weight[TAPS - 1 - w] * d_{t + w}, with d = grad * inv_scale and d past the row's end zero.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < width
    position = rows % seq_len
    acc = tl.zeros((ROWS, BLOCK), tl.float32)
    residual = acc
    for lead in tl.static_range(TAPS):
        weight = tl.load(weight_ptr + cols * TAPS + (TAPS - 1 - lead), mask=in_col, other=0.0).to(tl.float32)
        valid = (rows < n_rows) & (position + lead < seq_len)
        grad = tl.load(grad_ptr + (rows + lead)[:, None] * width + cols[None, :],
                       mask=valid[:, None] & in_col[None, :], other=0.0).to(tl.float32)  # fmt: skip
        scaled = grad * inv_scale
        if lead == 0:
            residual = scaled
        acc = tl.fma(weight[None, :], scaled, acc)
    mask = (rows < n_rows)[:, None] & in_col[None, :]
    tl.store(dx_ptr + rows[:, None] * width + cols[None, :], (residual + acc).to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(kernel, source: torch.Tensor, weight: torch.Tensor, inv_scale: float) -> torch.Tensor:
    seq_len, width = source.shape[-2:]
    n_rows = source.numel() // width
    out = torch.empty_like(source)
    grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK))
    # No contraction beyond the explicit fused multiply-adds: the eager form rounds each scale and sum on its own.
    kernel[grid](source, weight, out, n_rows, seq_len, width, inv_scale, TAPS=weight.shape[-1], ROWS=_ROWS,
                 BLOCK=_BLOCK, enable_fp_fusion=False)  # fmt: skip
    return out


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, inv_scale):
        ctx.save_for_backward(weight)
        ctx.inv_scale = inv_scale
        return _launch(_short_convolution_fwd_kernel, x, weight, inv_scale)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (weight,) = ctx.saved_tensors
        return _launch(_short_convolution_bwd_kernel, grad_out.contiguous(), weight, ctx.inv_scale), None, None


def short_convolution(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``((conv(x) + x) / sqrt(taps + 1)).to(x.dtype)`` over ``x`` ``[batch, tokens, channels]``, the causal depthwise
    convolution with the frozen ``weight`` ``[channels, taps]`` and no bias, in fp32 over each row from its first
    token. CUDA only; gradient for ``x`` only."""
    if x.dim() != 3 or weight.shape != (x.shape[-1], weight.shape[-1]):
        raise ValueError(
            f"short_convolution takes x [batch, tokens, channels] and weight [channels, taps], got {tuple(x.shape)} "
            f"and {tuple(weight.shape)}"
        )
    if weight.requires_grad:
        raise ValueError("short_convolution takes a frozen weight; a trained one keeps the eager convolution")
    taps = weight.shape[-1]
    # torch divides by a Python scalar as a multiply by its fp32 reciprocal.
    inv_scale = (torch.tensor(1.0) / torch.tensor(math.sqrt(taps + 1), dtype=torch.float32)).item()
    return _ShortConvolution.apply(x.contiguous(), weight.contiguous(), inv_scale)
