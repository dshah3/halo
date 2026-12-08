"""A plain PEFT LoRA ``Linear`` as one autograd node: the frozen base GEMM, ``x @ A^T``, and the ``B`` GEMM with the
base output added and the scale applied in its epilogue. Backward scales in the ``B`` GEMMs' epilogues and adds the
LoRA input gradient into the base one, so a layer takes two fewer elementwise launches in each direction.

The base output is PEFT's bits, and at a power-of-two scale so are the weight gradients. The output and the input
gradient round once where PEFT rounds twice (the delta, then the sum), so they can move by one bf16 ulp."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn.modules import module as _module

_upstream_forward = LoraLinear.forward


class _LoraLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling: float):
        out = F.linear(x, weight, bias)
        hidden = F.linear(x, lora_a)
        out.view(-1, out.shape[-1]).addmm_(hidden.view(-1, hidden.shape[-1]), lora_b.t(), alpha=scaling)
        ctx.save_for_backward(x, weight, lora_a, lora_b, hidden)
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, lora_a, lora_b, hidden = ctx.saved_tensors
        scaling = ctx.scaling
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        # beta=0 reads no destination; a power-of-two scale is exact in the epilogue, so these match PEFT's GEMMs on
        # the scaled gradient bit for bit.
        grad_hidden = torch.addmm(grad.new_empty(()), grad, lora_b, beta=0, alpha=scaling)
        grad_b = torch.addmm(grad.new_empty(()), grad.t(), hidden.view(-1, hidden.shape[-1]), beta=0, alpha=scaling)
        grad_a = torch.mm(grad_hidden.t(), x.reshape(-1, x.shape[-1]))
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(grad, weight)
            grad_x.addmm_(grad_hidden, lora_a)
            grad_x = grad_x.view(x.shape)
        return grad_x, None, None, grad_a, grad_b, None


def _hookless(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _fused_operands(layer: LoraLinear, x: torch.Tensor, args, kwargs):
    """``(weight, bias, A, B, scaling)`` when PEFT's forward would compute exactly base plus one scaled delta from
    plain bf16 or fp32 tensors, else ``None``."""
    if args or kwargs or layer.disable_adapters or layer.merged or type(layer) is not LoraLinear:
        return None
    active = [adapter for adapter in layer.active_adapters if adapter in layer.lora_A]
    if len(active) != 1 or active[0] in layer.lora_variant:
        return None
    adapter = active[0]
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    if (
        type(base) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or type(layer.lora_dropout[adapter]) is not nn.Identity
        or not all(_hookless(module) for module in (layer, base, lora_a, lora_b))
        or _module._global_forward_hooks
        or _module._global_forward_pre_hooks
        or _module._global_backward_hooks
        or _module._global_backward_pre_hooks
        or torch.is_autocast_enabled(x.device.type)
    ):
        return None
    weight, bias = base.weight, base.bias
    tensors = (x, weight, lora_a.weight, lora_b.weight) + ((bias,) if bias is not None else ())
    if (
        weight.requires_grad
        or (bias is not None and bias.requires_grad)
        or x.dim() < 2
        or not x.is_cuda
        or any(isinstance(t, DTensor) for t in tensors)
        or any(t.dtype != x.dtype or t.device != x.device for t in tensors)
        or x.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    scaling = layer.scaling[adapter]
    if not isinstance(scaling, (int, float)):
        return None
    return weight, bias, lora_a.weight, lora_b.weight, float(scaling)


def _forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    operands = _fused_operands(self, x, args, kwargs)
    if operands is None:
        return _upstream_forward(self, x, *args, **kwargs)
    self._check_forward_args(x)
    return _LoraLinearFunction.apply(x, *operands)


def patch_lora_linear_forward() -> None:
    """Route PEFT's ``lora.Linear`` forward through :class:`_LoraLinearFunction` wherever it applies, and through
    PEFT's own forward elsewhere. Idempotent."""
    LoraLinear.forward = _forward
