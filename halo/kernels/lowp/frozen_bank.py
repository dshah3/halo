"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.autograd import Function

from halo.hardware import supports_native_grouped_mm
from halo.kernels.grouped_mm import grouped_mm_grads, grouped_mm_kernel
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.frozen_bank_mm_triton import bank_grouped_mm, supports_bank_grouped_mm
from halo.kernels.lowp.mxfp8_mma_triton import mxfp8_grouped_mm, quantize_rows_mxfp8, supports_mxfp8_mma
from halo.kernels.lowp.nvfp4_mma_triton import nvfp4_grouped_mm, supports_nvfp4_mma
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4
# Experts per bf16 transient while an input-gradient copy is built: ~170 MB on Inkling-2-Mini's gate/up bank.
_INPUT_GRAD_EXPERT_CHUNK = 16

# The attribute an expert container carries naming the projections whose forward quantizes activations to the bank's
# own format.
QUANTIZED_ACTIVATION_SLOTS_ATTR = "frozen_quantized_activation_slots"
# The attribute naming the projections that keep an MXFP8 copy for their input gradient.
MXFP8_INPUT_GRAD_SLOTS_ATTR = "frozen_mxfp8_input_grad_slots"

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 scale per expert, ``[E]``, or per expert and row group, ``[E, G]``, which
    splits each expert's ``N`` rows into ``G`` equal groups in order (a fused gate/up's two halves).
    ``quantizes_activations``: the forward quantizes its activations to the bank's format and runs on SM120's
    block-scaled tensor cores, FP4 for NVFP4 (W4A4) and FP8 for MXFP8 (W8A8), as the release declares for the
    projection. ``input_grad_data`` / ``input_grad_scales``: an MXFP8 copy of the bf16
    weight, e4m3 ``[E, K, N]`` with ue8m0 scales per 32 along ``N`` (:func:`build_mxfp8_input_grad_weight`), whose
    input gradient then runs on FP8 tensor cores."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None
    quantizes_activations: bool = False
    input_grad_data: torch.Tensor | None = None
    input_grad_scales: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "mxfp8":
            global_ok, expected_global = actual_global is None, "none"
        else:
            global_ok = (
                actual_global is not None
                and actual_global[:1] == (self.num_experts,)
                and (
                    len(actual_global) == 1
                    or (len(actual_global) == 2 and actual_global[1] > 0 and self.out_features % actual_global[1] == 0)
                )
            )
            expected_global = f"[{self.num_experts}] or [{self.num_experts}, G] with G dividing {self.out_features}"
        if self.quantizes_activations and not (
            supports_nvfp4_mma(self.data, self.in_features)
            if self.quant_format == "nvfp4"
            else supports_mxfp8_mma(self.data.device, self.in_features)
        ):
            raise ValueError(
                f"A {self.quant_format} bank of K={self.in_features} on {self.data.device} cannot quantize its "
                f"activations: the W4A4 and W8A8 GEMMs take a bank on an SM120 GPU with K a multiple of 128."
            )
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self._row_global_scale(lo, hi),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out

    def _row_global_scale(self, start: int, end: int) -> torch.Tensor:
        """Experts ``[start, end)``'s global scale per output row, ``[E, N, 1]``, as the eager dequant broadcasts it."""
        scale = self.global_scale[start:end].reshape(end - start, -1, 1)
        return scale.repeat_interleave(self.out_features // scale.shape[1], dim=1)


def build_mxfp8_input_grad_weight(bank: FrozenExpertBank) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(e4m3 [E, K, N], ue8m0 [E, K, N/32])``: the bank's bf16 weight transposed and quantized per 32 along ``N``,
    the input gradient's contraction, about one byte per weight. None off an SM120 GPU or for ``N`` not a multiple of
    128, where :func:`mxfp8_grouped_mm` does not run."""
    if not supports_mxfp8_mma(bank.data.device, bank.out_features):
        return None
    experts, n, k = bank.num_experts, bank.out_features, bank.in_features
    data = torch.empty(experts, k, n, dtype=torch.float8_e4m3fn, device=bank.data.device)
    scales = torch.empty(experts, k, n // 32, dtype=torch.uint8, device=bank.data.device)
    for lo in range(0, experts, _INPUT_GRAD_EXPERT_CHUNK):
        hi = min(lo + _INPUT_GRAD_EXPERT_CHUNK, experts)
        weight = bank.dequantize_linear(lo, hi).transpose(1, 2).reshape((hi - lo) * k, n)
        chunk_data, chunk_scales = quantize_rows_mxfp8(weight)
        data[lo:hi] = chunk_data.view(hi - lo, k, n)
        scales[lo:hi] = chunk_scales.view(hi - lo, k, n // 32)
    return data, scales


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, as a kernel's first launch
    compiles it. A bank on the eager path launches nothing."""
    warmed = set()
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts. An NVFP4 bank's global scale
    is the stored one, divided by the slot's denominator where the release stores one."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            global_scale = experts._buffers[slot.global_scale][rows].float()
            if slot.global_denominator is not None:
                global_scale = global_scale / experts._buffers[slot.global_denominator].float()
            global_scale = global_scale.contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


# Mean rows per expert up to which decoding in the GEMM beats a whole-bank dequant then the bf16 GEMM: the decode
# repeats per row tile, so it wins at 64 and 256 rows per expert on Inkling-2-Mini's banks and loses at 1024.
_DECODE_IN_GEMM_MAX_ROWS_PER_EXPERT = 512


def _decodes_in_gemm(bank: FrozenExpertBank, mat_a: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether a ragged bf16 GEMM over ``bank`` reads it packed, decoding each tile in registers, rather than through a
    whole-bank bf16 dequant: on a GPU without torch's native grouped GEMM, where it was measured, at few rows per
    expert. Decided from shapes alone, so no host sync."""
    return (
        offs is not None
        and mat_a.dtype == torch.bfloat16
        and mat_a.shape[0] <= _DECODE_IN_GEMM_MAX_ROWS_PER_EXPERT * bank.num_experts
        and supports_bank_grouped_mm(bank.data, bank.in_features, bank.out_features)
        and not supports_native_grouped_mm(bank.data.device)
    )


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs)
        if bank.quantizes_activations and offs is not None:
            if bank.quant_format == "mxfp8":
                return mxfp8_grouped_mm(mat_a, bank.data, bank.scales.view(torch.uint8), offs)
            return nvfp4_grouped_mm(mat_a, bank.data, bank.scales, bank.global_scale, offs)
        if _decodes_in_gemm(bank, mat_a, offs):
            return bank_grouped_mm(mat_a, bank.data, bank.scales, bank.global_scale, offs, contract_k=True)
        return grouped_mm_kernel(mat_a, bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2), offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (offs,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        return frozen_bank_input_grad(grad_output, ctx.bank, offs=offs), None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights. A bank that quantizes
    its activations gives them a straight-through bf16 input gradient."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)


def frozen_bank_input_grad(
    grad_output: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None
) -> torch.Tensor:
    """The gradient of :func:`frozen_bank_grouped_mm` to its activations: on FP8 tensor cores where the bank holds an
    MXFP8 input-gradient copy, the gradient quantized per 32 as the GEMM loads it."""
    offs = None if offs is None else offs.to(torch.int32)
    if bank.input_grad_data is not None and offs is not None:
        return mxfp8_grouped_mm(grad_output, bank.input_grad_data, bank.input_grad_scales, offs)
    if _decodes_in_gemm(bank, grad_output, offs):
        return bank_grouped_mm(
            grad_output.contiguous(), bank.data, bank.scales, bank.global_scale, offs, contract_k=False
        )
    weight = bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
    return grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)[0]
