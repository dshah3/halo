"""Triton kernels for an RMS norm with a frozen weight that reads a wider input than it writes:
``(x * rsqrt(mean(x²) + eps) * weight)`` in fp32, stored at the weight's dtype. One launch per direction where the
eager form writes an fp32 output and casts it, and its backward casts the narrow incoming gradient up before the
norm's own. The mean of squares reduces in Triton's order, not aten's, so outputs can differ from ``F.rms_norm``
by one rounding of the narrow dtype. One program per row, no atomic: repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Widest row one program holds in registers.
MAX_FROZEN_RMS_NORM_WIDTH = 16384


@triton.jit(do_not_specialize=["n_rows"])
def _frozen_rms_norm_fwd_kernel(x_ptr, weight_ptr, out_ptr, rstd_ptr, n_rows, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(out_ptr + row * width + cols, (x * rstd * weight).to(out_ptr.dtype.element_ty), mask=in_col)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _frozen_rms_norm_bwd_kernel(x_ptr, weight_ptr, rstd_ptr, grad_ptr, dx_ptr, n_rows, width, BLOCK: tl.constexpr):
    # dx = rstd * (g - x * rstd² * mean(g * x)), g = grad * weight.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32) * weight
    rstd = tl.load(rstd_ptr + row)
    correction = tl.sum(g * x, axis=0) / width * rstd * rstd
    tl.store(dx_ptr + row * width + cols, (rstd * (g - x * correction)).to(dx_ptr.dtype.element_ty), mask=in_col)


def _num_warps(block: int) -> int:
    return min(16, max(1, block // 256))


class _FrozenRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        width = x.shape[-1]
        n_rows = x.numel() // width
        out = torch.empty(x.shape, device=x.device, dtype=weight.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _frozen_rms_norm_fwd_kernel[(n_rows,)](x, weight, out, rstd, n_rows, width, eps, BLOCK=block,
                                               num_warps=_num_warps(block))  # fmt: skip
        ctx.save_for_backward(x, weight, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        width = x.shape[-1]
        n_rows = x.numel() // width
        dx = torch.empty_like(x)
        block = triton.next_power_of_2(width)
        _frozen_rms_norm_bwd_kernel[(n_rows,)](x, weight, rstd, grad_out.contiguous(), dx, n_rows, width,
                                               BLOCK=block, num_warps=_num_warps(block))  # fmt: skip
        return dx, None, None


def frozen_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``F.rms_norm(x.float(), weight.float())`` over the last axis, returned at ``weight``'s dtype, for a frozen
    ``weight`` of ``x``'s width. CUDA only; gradient for ``x`` only, at ``x``'s dtype."""
    width = x.shape[-1]
    if weight.shape != (width,):
        raise ValueError(f"frozen_rms_norm takes a weight of shape ({width},), got {tuple(weight.shape)}")
    if width > MAX_FROZEN_RMS_NORM_WIDTH:
        raise ValueError(f"frozen_rms_norm takes rows up to {MAX_FROZEN_RMS_NORM_WIDTH} wide, got {width}")
    if weight.requires_grad:
        raise ValueError("frozen_rms_norm takes a frozen weight; a trained one keeps F.rms_norm")
    return _FrozenRmsNorm.apply(x.contiguous(), weight.contiguous(), float(eps))
