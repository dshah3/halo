"""Frozen quantized expert banks on an EP layer: a container the frozen loader filled per the family's
``frozen_expert_slots`` becomes one :class:`FrozenExpertBank` per projection, which the expert GEMMs dequantize per call
and no gather exports; a container of float experts keeps the parameter path."""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.expert_lora import ExpertLoraTarget
from halo.kernels.lowp.frozen_bank import (
    MXFP8_INPUT_GRAD_SLOTS_ATTR,
    QUANTIZED_ACTIVATION_SLOTS_ATTR,
    FrozenExpertBank,
    build_frozen_banks,
    build_mxfp8_input_grad_weight,
    frozen_bank_grouped_mm,
    frozen_bank_input_grad,
)
from halo.models.moe.family_specs import MoEFamilySpec

# This layer's buffers per frozen projection: packed data, block scales, NVFP4's global scale, and the MXFP8
# input-gradient copy's data and scales.
_FROZEN_PARTS = ("_frozen_data", "_frozen_scales", "_frozen_global", "_frozen_grad_data", "_frozen_grad_scales")


class EPFrozenBankMixin:
    """Listed before the EP base in a family layer's bases, so its overrides of the base's expert hooks run first."""

    FAMILY: ClassVar[MoEFamilySpec]
    SUPPORTS_FROZEN_BANKS: ClassVar[bool] = True
    expert_start: int
    expert_end: int

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        slots = self.FAMILY.frozen_expert_slots
        # The frozen loader registers every slot's scales; a bf16 container holds none.
        if slots[0].scale not in experts._buffers:
            super()._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
            return
        banks = build_frozen_banks(
            experts, slots, self.expert_start, self.expert_end, already_sharded=weights_already_sharded
        )
        self._frozen_formats = {name: bank.quant_format for name, bank in banks.items()}
        self._frozen_quantized_activations = frozenset(getattr(experts, QUANTIZED_ACTIVATION_SLOTS_ATTR, ()))
        copied = frozenset(getattr(experts, MXFP8_INPUT_GRAD_SLOTS_ATTR, ()))
        for name, bank in banks.items():
            # A marked projection takes its input gradient on FP8 tensor cores, from a copy laid out for it.
            input_grad = build_mxfp8_input_grad_weight(bank) if name in copied else None
            input_grad = input_grad or (None, None)
            parts = (bank.data, bank.scales, bank.global_scale, *input_grad)
            # Not persistent: a bank reloads from the release, and no checkpoint of this layer may carry it.
            for part, tensor in zip(_FROZEN_PARTS, parts, strict=True):
                if tensor is not None:
                    self.register_buffer(f"{name}{part}", tensor, persistent=False)

    @property
    def has_frozen_banks(self) -> bool:
        return bool(getattr(self, "_frozen_formats", None))

    def build_frozen_bank(self, name: str) -> FrozenExpertBank:
        """The bank over this layer's current buffers, so a device move is seen."""
        data, scales, global_scale, grad_data, grad_scales = (
            getattr(self, f"{name}{part}", None) for part in _FROZEN_PARTS
        )
        return FrozenExpertBank(
            self._frozen_formats[name],
            data,
            scales,
            global_scale,
            name in self._frozen_quantized_activations,
            grad_data,
            grad_scales,
        )

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        return tuple(self.build_frozen_bank(name) for name in getattr(self, "_frozen_formats", ()))

    def frozen_bank_weight_count(self) -> int:
        return sum(bank.num_experts * bank.out_features * bank.in_features for bank in self.frozen_expert_banks())

    def start_gather_expert_state_dict(self, **kwargs):
        if self.has_frozen_banks:
            raise ValueError(
                f"{type(self).__name__} holds frozen quantized expert banks, which no gather, merged save or weight "
                f"sync exports. Save the adapters, or train from a bf16 checkpoint without frozen_quantized_experts."
            )
        return super().start_gather_expert_state_dict(**kwargs)

    @property
    def _stores_fused_glu(self) -> bool:
        return self.has_frozen_banks or super()._stores_fused_glu

    def _expert_intermediate_width(self) -> int:
        if not self.has_frozen_banks:
            return super()._expert_intermediate_width()
        return self.build_frozen_bank("down_proj").in_features

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return frozen_bank_grouped_mm(x.to(out_dtype), self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_frozen(self, weight_attr: str) -> bool:
        return self.has_frozen_banks or super()._expert_base_frozen(weight_attr)

    def _expert_base_input_grad(
        self, grad: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_input_grad(grad, weight_attr, offs, out_dtype)
        return frozen_bank_input_grad(grad, self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj_single(idx, x, weight_attr)
        with torch.no_grad():
            weight = self.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0]
        return x @ weight.to(x.dtype).t()

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """A bank's adapters take its matmul-convention ``[E, K, N]`` shape in bf16, in the family's root order so the
        adapter inits draw the RNG as the bf16 path does."""
        if not self.has_frozen_banks:
            yield from super()._expert_lora_targets()
            return
        for name in (root for root in self.FAMILY.expert_weight_roots if root in self._frozen_formats):
            bank = self.build_frozen_bank(name)
            yield ExpertLoraTarget(
                name, (bank.num_experts, bank.in_features, bank.out_features), torch.bfloat16, bank.data.device
            )
