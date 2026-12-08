"""Triton kernels for the elementwise chains around Inkling 2's attention, each one launch per direction where the
eager form makes a pass over fp32 copies per op:

- :func:`head_norm`: the per-vector norms on query, key, value and relative states: the L2 clip, optionally after a
  per-head scale and before a per-token log scale, and the unweighted RMS norm;
- :func:`sigmoid_gated`: the gated output projection's ``(x.float() * sigmoid(gate.float())).to(x.dtype)``.

Backwards are closed form and recompute from the saved inputs; one program per tile, no atomic: repeatable. Token
counts are not specialized, so a warm-up at the model's widths covers every sequence length. Frozen parameters only:
a caller whose scale trains keeps the eager form."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements of one head-norm program's ``[rows, columns]`` tile, and the widest vector it takes.
_HEAD_TILE = 4096
MAX_HEAD_NORM_WIDTH = 8192
# Elements one gate program covers.
_GATE_BLOCK = 1024

_RMS = 0
_L2_CLIP = 1


@triton.jit
def _head_norm_terms(x, cols, scale_ptr, rows, num_heads, width, in_col, eps, threshold, MODE: tl.constexpr,
                     SCALED: tl.constexpr):  # fmt: skip
    # z = x * scale; RMS: c = rsqrt(mean z^2 + eps); clip: c = min(threshold / (|z| + 1e-6), 1).
    if SCALED:
        head = rows % num_heads
        scale = tl.load(scale_ptr + head[:, None] * width + cols[None, :], mask=in_col[None, :], other=0.0)
        z = x * scale.to(tl.float32)
    else:
        scale = tl.full(x.shape, 1.0, tl.float32)
        z = x
    squares = tl.sum(z * z, axis=1)
    if MODE == 0:
        coefficient = tl.rsqrt(squares / width + eps)
        active = coefficient == coefficient
    else:
        norm = tl.sqrt(squares)
        ratio = threshold / (norm + 1e-6)
        active = ratio <= 1.0
        coefficient = tl.where(active, ratio, 1.0)
    return z, scale, squares, coefficient, active


@triton.jit
def _log_scale(positions_ptr, rows, num_heads, alpha, n_floor):
    position = tl.load(positions_ptr + rows // num_heads).to(tl.float32)
    return 1.0 + alpha * tl.log(tl.maximum((position + 1.0) / n_floor, 1.0))


@triton.jit(do_not_specialize=["n_rows"])
def _head_norm_fwd_kernel(
    x_ptr, scale_ptr, positions_ptr, out_ptr, n_rows, num_heads, width, eps, threshold, alpha, n_floor,
    MODE: tl.constexpr, SCALED: tl.constexpr, LOG_SCALED: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    in_col = cols < width
    mask = (rows[:, None] < n_rows) & in_col[None, :]
    offsets = rows[:, None] * width + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    z, _, _, coefficient, _ = _head_norm_terms(x, cols, scale_ptr, rows, num_heads, width, in_col, eps, threshold,
                                               MODE, SCALED)  # fmt: skip
    y = z * coefficient[:, None]
    if LOG_SCALED:
        # Upstream rounds the clipped states to the run dtype before the log scale.
        y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        tau = _log_scale(positions_ptr, tl.minimum(rows, n_rows - 1), num_heads, alpha, n_floor)
        y = y * tau[:, None]
    tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _head_norm_bwd_kernel(
    x_ptr, scale_ptr, positions_ptr, grad_ptr, dx_ptr, n_rows, num_heads, width, eps, threshold, alpha, n_floor,
    MODE: tl.constexpr, SCALED: tl.constexpr, LOG_SCALED: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With y = c z: dz = c dy + z (dc/dz . dy), where RMS gives dc/dz = -c^3 z / width and an active clip
    # dc/dz = -threshold / (|z| + 1e-6)^2 * z / |z|; dx = scale * dz.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    in_col = cols < width
    mask = (rows[:, None] < n_rows) & in_col[None, :]
    offsets = rows[:, None] * width + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if LOG_SCALED:
        grad = grad * _log_scale(positions_ptr, tl.minimum(rows, n_rows - 1), num_heads, alpha, n_floor)[:, None]
    z, scale, squares, coefficient, active = _head_norm_terms(x, cols, scale_ptr, rows, num_heads, width, in_col,
                                                              eps, threshold, MODE, SCALED)  # fmt: skip
    dot = tl.sum(z * grad, axis=1)
    if MODE == 0:
        slope = -coefficient * coefficient * coefficient / width
    else:
        norm = tl.sqrt(squares)
        shifted = norm + 1e-6
        slope = tl.where(active & (norm > 0), -threshold / (shifted * shifted * norm), 0.0)
    dz = coefficient[:, None] * grad + z * (slope * dot)[:, None]
    tl.store(dx_ptr + offsets, (dz * scale).to(dx_ptr.dtype.element_ty), mask=mask)


def _head_layout(width: int) -> dict:
    block = triton.next_power_of_2(width)
    return {"ROWS": max(1, _HEAD_TILE // block), "BLOCK": block}


class _HeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, positions, num_heads, mode, eps, threshold, alpha, n_floor):
        width = x.shape[-1]
        n_rows = x.numel() // width
        out = torch.empty_like(x)
        layout = _head_layout(width)
        flags = {"MODE": mode, "SCALED": scale is not None, "LOG_SCALED": positions is not None}
        args = (num_heads, width, eps, threshold, alpha, n_floor)
        _head_norm_fwd_kernel[(triton.cdiv(n_rows, layout["ROWS"]),)](
            x, scale if scale is not None else x, positions if positions is not None else x, out, n_rows, *args,
            **flags, **layout,
        )  # fmt: skip
        ctx.save_for_backward(x, scale, positions)
        ctx.args, ctx.flags = args, flags
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, scale, positions = ctx.saved_tensors
        width = x.shape[-1]
        n_rows = x.numel() // width
        dx = torch.empty_like(x)
        layout = _head_layout(width)
        _head_norm_bwd_kernel[(triton.cdiv(n_rows, layout["ROWS"]),)](
            x, scale if scale is not None else x, positions if positions is not None else x, grad_out.contiguous(),
            dx, n_rows, *ctx.args, **ctx.flags, **layout,
        )  # fmt: skip
        return dx, None, None, None, None, None, None, None, None


def head_norm(
    x: torch.Tensor,
    *,
    eps: float | None = None,
    threshold: float | None = None,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Each ``[..., width]`` vector of ``x``, in fp32, times a frozen ``[heads, width]`` ``scale`` (the second to last
    axis of ``x`` the heads), then normalized: the unweighted RMS norm with ``eps``, or the L2 clip to
    ``threshold``. With ``log_scaling`` ``(alpha, n_floor)``, the result in ``x``'s dtype is scaled by
    ``1 + alpha * log(max((position + 1) / n_floor, 1))`` of each token's ``position_ids`` (``[batch, tokens]``,
    ``x`` ``[batch, tokens, heads, width]``). Returns ``x``'s dtype and shape; CUDA only, gradient for ``x`` only."""
    if (eps is None) == (threshold is None):
        raise ValueError("head_norm takes one of eps (RMS norm) or threshold (L2 clip)")
    width = x.shape[-1]
    if width > MAX_HEAD_NORM_WIDTH:
        raise ValueError(f"head_norm takes vectors up to {MAX_HEAD_NORM_WIDTH} wide, got {width}")
    num_heads = 1
    if scale is not None:
        num_heads = scale.shape[0]
        if scale.shape != (x.shape[-2], width):
            raise ValueError(f"head_norm's scale is [heads, width] = {tuple(x.shape[-2:])}, got {tuple(scale.shape)}")
        scale = scale.detach().contiguous()
    positions = None
    alpha = n_floor = 1.0
    if log_scaling is not None:
        if x.dim() != 4 or position_ids is None:
            raise ValueError("head_norm's log scale takes [batch, tokens, heads, width] states and position_ids")
        alpha, n_floor = log_scaling
        num_heads = x.shape[-2]
        positions = position_ids.expand(x.shape[:2]).contiguous()
    mode = _RMS if eps is not None else _L2_CLIP
    return _HeadNorm.apply(
        x.contiguous(), scale, positions, num_heads, mode, eps or 0.0, threshold or 0.0, float(alpha), float(n_floor)
    )


@triton.jit(do_not_specialize=["n"])
def _gate_fwd_kernel(x_ptr, gate_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=mask).to(tl.float32))
    tl.store(out_ptr + offsets, (x * gate).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _gate_bwd_kernel(x_ptr, gate_ptr, grad_ptr, dx_ptr, dgate_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=mask).to(tl.float32))
    grad = tl.load(grad_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(dx_ptr + offsets, (grad * gate).to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_ptr + offsets, (grad * x * gate * (1 - gate)).to(dgate_ptr.dtype.element_ty), mask=mask)


class _SigmoidGated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        out = torch.empty_like(x)
        n = x.numel()
        _gate_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](x, gate, out, n, BLOCK=_GATE_BLOCK)
        ctx.save_for_backward(x, gate)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, gate = ctx.saved_tensors
        dx, dgate = torch.empty_like(x), torch.empty_like(gate)
        n = x.numel()
        _gate_bwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](x, gate, grad_out.contiguous(), dx, dgate, n,
                                                         BLOCK=_GATE_BLOCK)  # fmt: skip
        return dx, dgate


def sigmoid_gated(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x.float() * sigmoid(gate.float())).to(x.dtype)`` for two same-shape tensors. CUDA only; each gradient keeps
    its input's dtype."""
    if x.shape != gate.shape:
        raise ValueError(f"sigmoid_gated takes two tensors of one shape, got {x.shape} and {gate.shape}")
    return _SigmoidGated.apply(x.contiguous(), gate.contiguous())
