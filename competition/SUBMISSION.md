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

The tree is `b33183c` plus one squashed commit of the private integration branch. Every change is general Halo code: each one keys on the GPU, on what the model release declares, or on tokens per forward, and none keys on the benchmark shape.

- On SM120, torch's `grouped_mm` falls back to one matrix multiply per expert with a host sync. Halo routes those GPUs to a Triton grouped GEMM that schedules its tiles on the device and loads through TMA where the operands are aligned.
- The release ships layers 0 to 19 as NVFP4 and layers 20 to 23 as MXFP8. Halo keeps those banks packed and decodes them inside the GEMM, using the hardware e2m1 conversion on SM100 and SM120.
- The release's quantization config asks for NVFP4 activations on layers 0 to 19 and MXFP8 activations on layers 20 to 23. The expert forward runs W4A4 on the FP4 tensor cores with Four Over Six scale selection, and W8A8 on the MXFP8 layers. From 4,096 tokens per forward, the expert input gradient runs on the FP8 tensor cores against an MXFP8 copy of each bank. The experts are frozen, so no expert weight gradient is computed in low precision.
- CUDA graphs replay the reentrant checkpointed layer calls. The frozen expert outputs are kept across the recompute, in buffers outside the graph pool. Where measured memory allows, a call keeps all of its activations and skips the recompute; calls are picked by forward time saved per byte kept.
- From 4,096 tokens per row, a Triton kernel computes the relative-position bias and the document mask inside the score tile, forward and backward. Shorter rows stay on FlexAttention with SM120 tile sizes and one launch for the whole batch.
- Fused Triton kernels replace the block attention residual, the message gate, the head norms and output gate, the softcapped SwiGLU combine and the frozen short convolution. Each frozen-weight RMS norm stores its bf16 output in one launch instead of normalizing in fp32 and casting.
- Inkling's softcapped, vocabulary-cut head runs through Liger's fused linear cross-entropy, so the full logits tensor is never allocated. Each LoRA-adapted linear runs as one autograd node, and the bf16 AdamW steps all tensors in one multi-tensor launch on SM120.

Three paths compute in lower precision than the base: the W4A4 expert forward, the W8A8 forward on the MXFP8 layers and the MXFP8 expert input gradient. The other changes keep the base's bf16 and fp32 formats. Some of them change the summation order, such as the grouped GEMM, the attention kernel and the fused loss head, the LoRA linear rounds its output and input gradient once instead of twice, and the frozen RMS norm reduces its mean of squares in a different order.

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

This entry targets single-GPU LoRA training of Inkling 2 Mini on RTX Blackwell. The SM120 kernels fall back to the upstream paths on other GPUs, and multi-GPU layouts were not measured. The low-precision expert paths run only where the model release declares quantized activations. The 200-step loss comparison against the base commit has passed at the 1k and 8k points but has not been run at every point of the matrix. The result will list the measured fit limits and any slower points.

## Acknowledgment

- Rules read and accepted by: @dshah3, 2026-12-05
