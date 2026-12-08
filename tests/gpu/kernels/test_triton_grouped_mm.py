#!/usr/bin/env python
"""Halo's Triton grouped GEMM against a per-expert fp32 ``torch.mm`` loop: forward, the input gradient through a
transposed (uncopied) weight view, and the grouped weight gradient, on ragged groups with empty experts and row counts
off every tile size. On a GPU without a native grouped kernel, ``grouped_mm`` must route to it without a host sync."""

import torch

from halo.hardware import supports_native_grouped_mm
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.grouped_mm_triton import triton_grouped_mm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Leading, interior and trailing empty experts; counts straddling the 64 and 128 row tiles.
RAGGED_COUNTS = (0, 1, 63, 64, 65, 0, 130, 7, 0)
# A bf16 output carries 8 mantissa bits; a row shifted into the wrong expert is off by O(1) of the output's scale.
REL_TOL = 2**-7


def _offsets(counts):
    return torch.cumsum(torch.tensor(counts, device=DEV), 0).to(torch.int32)


def _spans(counts):
    ends = torch.tensor(counts).cumsum(0).tolist()
    return list(zip([0, *ends[:-1]], ends, strict=True))


def _assert_close(out, ref, what):
    err = (out.float() - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert err <= REL_TOL * scale, f"{what}: max err {err:.3e} vs output scale {scale:.3e}"
    log(f"  {what}: max err {err:.2e} (scale {scale:.2e})")


def _operands(counts, k, n, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    a = torch.randn(sum(counts), k, device=DEV, generator=gen).bfloat16()
    b = (torch.randn(len(counts), k, n, device=DEV, generator=gen) * k**-0.5).bfloat16()
    return a, b


def _check_forward_and_input_grad(counts, k, n):
    a, b = _operands(counts, k, n)
    offs = _offsets(counts)
    spans = _spans(counts)
    ref = torch.cat([a[s:e].float() @ b[g].float() for g, (s, e) in enumerate(spans)])
    _assert_close(triton_grouped_mm(a, b, offs), ref, f"forward T={a.shape[0]} K={k} N={n}")

    grad = torch.randn(a.shape[0], n, device=DEV).bfloat16()
    b_t = b.transpose(-2, -1)
    assert not b_t.is_contiguous()
    ref = torch.cat([grad[s:e].float() @ b_t[g].float() for g, (s, e) in enumerate(spans)])
    _assert_close(triton_grouped_mm(grad, b_t, offs), ref, f"input grad through B^T view T={a.shape[0]}")


def test_ragged_groups_with_empty_experts():
    _check_forward_and_input_grad(RAGGED_COUNTS, k=96, n=80)


def test_operands_off_tma_alignment_take_the_pointer_kernel():
    """A 200-byte row stride is off TMA's 16-byte alignment, so these calls run the pointer kernel."""
    _check_forward_and_input_grad(RAGGED_COUNTS, k=100, n=72)


def test_production_shape_with_skewed_routing():
    """128 experts, 8192 rows, Inkling's hidden 2304: routing skewed enough to leave experts empty."""
    torch.manual_seed(0)
    probs = torch.distributions.Dirichlet(torch.full((128,), 0.3)).sample()
    counts = torch.distributions.Multinomial(8192, probs).sample().long().tolist()
    assert 0 in counts and sum(counts) == 8192
    _check_forward_and_input_grad(counts, k=2304, n=1152)


def test_grouped_weight_gradient_zeroes_empty_experts():
    a, _ = _operands(RAGGED_COUNTS, k=96, n=80)
    grad = torch.randn(a.shape[0], 72, device=DEV).bfloat16()
    offs = _offsets(RAGGED_COUNTS)
    a_t = a.transpose(0, 1)
    out = triton_grouped_mm(a_t, grad, offs)
    assert out.shape == (len(RAGGED_COUNTS), 96, 72)
    ref = torch.stack([a_t[:, s:e].float() @ grad[s:e].float() for s, e in _spans(RAGGED_COUNTS)])
    for g, count in enumerate(RAGGED_COUNTS):
        if count == 0:
            assert out[g].abs().max().item() == 0.0, f"empty expert {g} got a nonzero weight grad"
    _assert_close(out, ref, "weight grad")


def test_the_autograd_wrapper_routes_here_without_a_host_sync():
    """Where torch has a native kernel, the wrapper must still agree with this kernel to tolerance."""
    a, b = _operands(RAGGED_COUNTS, k=96, n=80, seed=1)
    a.requires_grad_(True)
    b.requires_grad_(True)
    offs = _offsets(RAGGED_COUNTS)
    seed_grad = torch.randn(a.shape[0], 80, device=DEV).bfloat16()
    grouped_mm(a, b, offs=offs).backward(seed_grad)  # warms the autotuner, which syncs while it benchmarks
    a.grad = b.grad = None

    torch.cuda.set_sync_debug_mode("error")
    try:
        out = grouped_mm(a, b, offs=offs)
        out.backward(seed_grad)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    native = supports_native_grouped_mm()
    direct = triton_grouped_mm(a.detach(), b.detach(), offs)
    if native:
        _assert_close(out, direct.float(), "native wrapper vs triton")
    else:
        assert torch.equal(out, direct), "grouped_mm did not route to the Triton kernel on this GPU"
        assert torch.equal(b.grad, triton_grouped_mm(a.detach().transpose(0, 1), seed_grad, offs))
    log(f"  wrapper on {'native' if native else 'triton'} path, sync-free fwd+bwd")


@gpu_test_main(exact_world_size=1, prefix="triton_grouped_mm", partial_state=False)
def run(ctx) -> dict:
    log(f"Triton grouped GEMM tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "ragged_groups_with_empty_experts", test_ragged_groups_with_empty_experts)
    record_check(
        checks,
        "operands_off_tma_alignment_take_the_pointer_kernel",
        test_operands_off_tma_alignment_take_the_pointer_kernel,
    )
    record_check(checks, "production_shape_with_skewed_routing", test_production_shape_with_skewed_routing)
    record_check(checks, "weight_gradient_zeroes_empty_experts", test_grouped_weight_gradient_zeroes_empty_experts)
    record_check(
        checks, "wrapper_routes_without_a_host_sync", test_the_autograd_wrapper_routes_here_without_a_host_sync
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
