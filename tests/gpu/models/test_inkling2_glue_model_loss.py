#!/usr/bin/env python
"""A tiny Inkling-2-Mini with frozen weights on CUDA computes the same loss with each attention glue kernel as with
upstream's eager forward for that module, and with all of them, on one row and on a packed row: in fp32 to round-off,
in bf16 to well under the shift a wrong kernel makes. The module
tests check each kernel alone; this one checks how the model calls them."""

import contextlib

import torch
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2_loop import modeling_inkling2_loop

from halo.models.families.inkling2 import UPSTREAM_ATTENTION_GLUE_FORWARDS
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
TOKENS = 96
DOCUMENTS = (40, 3, 53)
# Wide enough that some head vectors clip and some do not.
INIT_STD = 0.3
FORWARD_FUSIONS = ("UnweightedRMSNorm", "L2Clip", "GatedOutputProjection")
PARAMETER_FUSIONS = {"ScaledL2Clip": "scale"}
RELATIVE_BOUNDS = {torch.float32: 1e-5, torch.bfloat16: 2e-3}


def _model(dtype):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype)
    with torch.no_grad():
        for param in model.parameters():
            if param.dim() >= 2:
                param.normal_(std=INIT_STD)
        # As from_pretrained loads a bf16 release: the short convolutions and the other pinned modules stay fp32.
        pinned = model._keep_in_fp32_modules_strict
        for name, param in model.named_parameters():
            if any(key in name for key in pinned):
                param.data = param.data.float()
    excite_messages(model)
    return model.requires_grad_(False).eval()


@contextlib.contextmanager
def _eager(model, names):
    """Upstream's forward for each class in ``names``; a kernel that a trained parameter turns off runs eager through
    that parameter."""
    saved = []
    for name in names:
        for modeling, prefix in ((modeling_inkling2, "Inkling2"), (modeling_inkling2_loop, "Inkling2Loop")):
            cls = getattr(modeling, f"{prefix}{name}")
            if name in FORWARD_FUSIONS:
                saved.append((cls, cls.forward))
                cls.forward = UPSTREAM_ATTENTION_GLUE_FORWARDS[f"{prefix}{name}"]
    trained = []
    for module in model.modules():
        kind = type(module).__name__.removeprefix("Inkling2Loop").removeprefix("Inkling2")
        targets = {"LogScaledL2Clip": "scale"} if "ScaledL2Clip" in names else {}
        targets |= {key: value for key, value in PARAMETER_FUSIONS.items() if key in names}
        if kind in targets:
            param = module.get_parameter(targets[kind])
            param.requires_grad_(True)
            trained.append(param)
    try:
        yield
    finally:
        for cls, forward in saved:
            cls.forward = forward
        for param in trained:
            param.requires_grad_(False)


def _loss(model, input_ids, position_ids):
    with torch.no_grad():
        return model(input_ids=input_ids, position_ids=position_ids, labels=input_ids, use_cache=False).loss.item()


def check_each_fusion(position_ids, label, dtype):
    bound = RELATIVE_BOUNDS[dtype]
    label = f"{label}, {dtype}"
    model = _model(dtype)
    input_ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), device=DEV)
    every = (*FORWARD_FUSIONS, *PARAMETER_FUSIONS)
    with _eager(model, every):
        stock = _loss(model, input_ids, position_ids)
    failures = []
    for name in every:
        with _eager(model, [other for other in every if other != name]):
            fused = _loss(model, input_ids, position_ids)
        log(f"  {label}: {name} alone moves the loss {fused - stock:+.3e} (stock {stock:.6f})")
        if abs(fused - stock) > bound * abs(stock):
            failures.append(f"{name}: {fused:.6f} vs stock {stock:.6f}")
    fused = _loss(model, input_ids, position_ids)
    log(f"  {label}: every kernel moves the loss {fused - stock:+.3e}")
    assert not failures and abs(fused - stock) <= bound * abs(stock), f"{label}: {failures}, all {fused} vs {stock}"


def test_one_row():
    for dtype in RELATIVE_BOUNDS:
        check_each_fusion(torch.arange(TOKENS, device=DEV)[None], "one row", dtype)


def test_packed_row():
    positions = torch.cat([torch.arange(length, device=DEV) for length in DOCUMENTS])[None]
    for dtype in RELATIVE_BOUNDS:
        check_each_fusion(positions, "packed row", dtype)


@gpu_test_main(exact_world_size=1, prefix="inkling2_glue_model_loss", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_row", test_one_row)
    record_check(checks, "packed_row", test_packed_row)
    return {"checks": checks}


if __name__ == "__main__":
    run()
