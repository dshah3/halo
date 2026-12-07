# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none selected in this draft
- Team lead: @dshah3
- Branch of the public fork: pending selection

## What changed and why

On RTX Blackwell, Halo uses a device-side schedule for the experts' grouped matrix multiplies. It keeps the frozen expert weights packed and uses the matching low-precision operations where supported. CUDA graphs reduce CPU launch overhead in checkpointed layer calls, and fused residual, attention, and loss kernels reduce intermediate copies and allocations. The larger attention path adds learned relative-position bias inside the score tile and preserves the document boundaries of packed rows.

## Result

Pending the complete paired sweep on the frozen submission tree.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1 --root /tmp/inkling-reference
```

Use one RTX PRO 6000 with the public Halo Blackwell 1.3.0 image. Cold launch time is pending verification.

## What it builds on

The reference workload uses Thinking Machines' Inkling 2 Mini checkpoint and the UltraChat supervised dataset. The implementation uses Triton, PyTorch CUDA graphs, the FlashAttention-2 algorithm, Four Over Six block scaling where declared by the model release, and Liger's fused linear cross-entropy.

## Platforms used

Modal hosts the single-GPU RTX PRO 6000 jobs for benchmarking and correctness checks. The GPU time and cost for the final comparison and clean reproduction are pending.

## Limits

This entry targets single-GPU LoRA training on RTX Blackwell. The final result will include the measured fit limits and any slower points.

## Acknowledgment

- Rules read and accepted by: @dshah3, 2026-12-05
