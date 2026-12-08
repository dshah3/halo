"""Frozen expert banks on an eagerly loaded model: a long-row single-process PEFT run whose adapter trains no routed
expert trades the bf16 experts ``from_pretrained`` dequantized from a packed release for the release's packed tensors,
which the expert GEMMs decode to the same bf16 values. The bf16 copy is freed: about 30 GB on Inkling-2-Mini. Where the
release declares activations in a projection's own format and the GPU is SM120, its forward runs W4A4 or W8A8."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from halo.checkpoint.reading import StreamingCheckpointReader, resolve_checkpoint_weights
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lowp.frozen_bank import MXFP8_INPUT_GRAD_SLOTS_ATTR, QUANTIZED_ACTIVATION_SLOTS_ATTR
from halo.model_loading.lazy_safetensors.conversion_selection import family_key_mapping
from halo.model_loading.lazy_safetensors.materialization import (
    assign_tensor_to_model,
    materialize_weight_plan,
    verify_loaded_shape,
)
from halo.model_loading.parallel.frozen_experts import (
    apply_frozen_bank_slots,
    find_quantized_activation_tensors,
    is_dequantized_packed_release,
    supports_frozen_experts,
)
from halo.model_loading.parallel.lazy_plan import WeightPlanner
from halo.models.moe.family_specs import find_moe_family_spec_for_config

logger = logging.getLogger(__name__)


# Tokens per forward from which a run keeps the release packed for memory: on a 96 GB RTX PRO 6000 Inkling-2-Mini's
# bf16 bank fits up to 8k tokens and runs out of memory at 16k.
PACKED_BANK_MIN_TOKENS = 16384
# Tokens per forward up to which a run keeps the release packed for speed: at Inkling-2-Mini's 64 rows per expert
# (1k tokens, top-8 of 128) the expert GEMMs stream the bank once per pass and the NVFP4 layers read about 3.5x fewer
# bytes packed; by 256 rows per expert (4k) they are compute-bound and the in-GEMM decode loses to the bf16 bank.
PACKED_BANK_MAX_BANDWIDTH_BOUND_TOKENS = 2048
# The same where the release's NVFP4 projections run W4A4: the FP4 tensor-core forward outruns the bf16 bank from
# 256 rows per expert, 4k tokens on Inkling-2-Mini.
W4A4_BANK_MIN_TOKENS = 4096
# Tokens per forward from which a projection with quantized activations also keeps an MXFP8 copy of its weight, about
# one byte per weight (23 GiB on Inkling-2-Mini), for its input gradient on FP8 tensor cores: from 256 rows per expert
# (4k tokens) that runs 1.7x the in-GEMM decode, while at 64 (1k) it gains under 10% of the dgrad.
MXFP8_INPUT_GRAD_MIN_TOKENS = 4096


def _tokens_per_forward(pc: ParallelismConfig) -> int:
    return pc.ep_rows_per_device * pc.ep_declared_max_length


def _runs_w4a4(model_path: str, device: torch.device) -> bool:
    """Whether the release declares NVFP4 activations for some tensor and ``device`` (SM120) has FP4 tensor cores."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 12
        and "nvfp4" in find_quantized_activation_tensors(model_path).values()
    )


def uses_eager_frozen_banks(pc: ParallelismConfig, config, model_path: str) -> bool:
    """Whether an undistributed load keeps ``config``'s release experts as frozen banks: ``pc`` allows it
    (:attr:`ParallelismConfig.keeps_frozen_release_experts`) and declares at most
    :data:`PACKED_BANK_MAX_BANDWIDTH_BOUND_TOKENS` or at least :data:`PACKED_BANK_MIN_TOKENS` (:data:`W4A4_BANK_MIN_TOKENS`
    where the release at ``model_path`` runs W4A4) per forward, the family's EP layer holds banks, and the release is one
    ``from_pretrained`` dequantizes. Static for the run, so every step takes the same GEMMs."""
    if not (
        pc.keeps_frozen_release_experts
        and supports_frozen_experts(find_moe_family_spec_for_config(config))
        and is_dequantized_packed_release(config)
        and torch.cuda.is_available()
    ):
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    min_tokens = W4A4_BANK_MIN_TOKENS if _runs_w4a4(model_path, device) else PACKED_BANK_MIN_TOKENS
    tokens = _tokens_per_forward(pc)
    return tokens <= PACKED_BANK_MAX_BANDWIDTH_BOUND_TOKENS or tokens >= min_tokens


def _mark_quantized_activations(model: nn.Module, plans, declared: dict[str, str], *, input_grad_copy: bool) -> None:
    """Name on each expert container the packed projections whose release tensors ``declared`` lists with activations
    in the projection's own format (NVFP4 for an NVFP4 bank, MXFP8 for an MXFP8 one), and with ``input_grad_copy``
    name them again as the ones that keep an MXFP8 copy for their input gradient."""
    for plan in plans:
        container, _, weight = plan.model_key.rpartition(".")
        module = model.get_submodule(container)
        bank_format = "nvfp4" if module._buffers[weight].dtype == torch.uint8 else "mxfp8"
        if all(declared.get(key) == bank_format for key in plan.disk_keys):
            attrs = (
                (QUANTIZED_ACTIVATION_SLOTS_ATTR, MXFP8_INPUT_GRAD_SLOTS_ATTR)
                if input_grad_copy
                else (QUANTIZED_ACTIVATION_SLOTS_ATTR,)
            )
            for attr in attrs:
                setattr(module, attr, getattr(module, attr, frozenset()) | {weight})


def load_eager_frozen_banks(model: nn.Module, model_path: str, pc: ParallelismConfig) -> None:
    """Swap every expert container ``model_path`` stores packed for buffers holding its packed tensors, read through
    the family's lazy mapping onto the device the model sits on; refuses a bank buffer the checkpoint leaves unread.
    From :data:`MXFP8_INPUT_GRAD_MIN_TOKENS` per forward under ``pc``, a projection with quantized activations is also
    marked for an MXFP8 input-gradient copy."""
    device = next(model.parameters()).device
    apply_frozen_bank_slots(model, model_path)
    state = model.state_dict(keep_vars=True)
    bank_keys = {key for key, tensor in state.items() if tensor.is_meta}
    weights = resolve_checkpoint_weights(model_path)
    disk_to_model, fanout = family_key_mapping(model, list(weights.weight_map))
    plans = WeightPlanner(None).build(
        weights.weight_map,
        disk_to_model,
        set(state),
        fanout=fanout,
        ignore_unexpected=getattr(model, "_keys_to_ignore_on_load_unexpected", None) or (),
    )
    plans = [plan for plan in plans if plan.model_key in bank_keys]
    requested = {key for plan in plans for key in plan.disk_keys}
    with StreamingCheckpointReader(model_path, requested) as reader:
        for plan in plans:
            tensor = materialize_weight_plan(plan, lambda key, _plan: reader.get(key))
            verify_loaded_shape(model, plan.model_key, f"checkpoint key(s) {plan.disk_keys}", tensor)
            assign_tensor_to_model(model, plan.model_key, tensor.to(device))
    if _runs_w4a4(model_path, device):
        _mark_quantized_activations(
            model,
            plans,
            find_quantized_activation_tensors(model_path),
            input_grad_copy=_tokens_per_forward(pc) >= MXFP8_INPUT_GRAD_MIN_TOKENS,
        )
    unread = sorted(bank_keys - {plan.model_key for plan in plans})
    if unread:
        raise RuntimeError(
            f"frozen expert banks: no checkpoint key in {model_path} loads {unread[:4]}; the family's lazy mapping "
            f"does not reach the release's packed experts."
        )
    # The bf16 experts' blocks go back to the device for the activations to take whole.
    torch.cuda.empty_cache()
    quantized, copied = (
        sum(len(getattr(module, attr, ())) for module in model.modules())
        for attr in (QUANTIZED_ACTIVATION_SLOTS_ATTR, MXFP8_INPUT_GRAD_SLOTS_ATTR)
    )
    logger.info(
        f"Kept {len(bank_keys)} packed expert tensors of the release as frozen banks; {quantized} projections quantize "
        f"their activations (W4A4 or W8A8), {copied} take their input gradient from an MXFP8 copy"
    )
