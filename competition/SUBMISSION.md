# Faster Inkling 2 Mini LoRA training on one RTX PRO 6000

- Team lead: @dshah3 · [Writeup](https://huggingface.co/spaces/devinshah16/opt-inkling2-mini-rtx-6000)
- Track: `opt-inkling` · Category: `sft-step-time` · Public fork branch: `competition`
- Model: `thinkingmachines/Inkling-2-Mini` · Reference row: `inkling2-mini-sft-lora-1gpu`

## Result

The reference kit measured **3.4798× throughput** across the seven points that fit on both checkouts. Geometric mean throughput rose from **1,419.1 to 4,938.1 tokens/s/GPU**. The optimized checkout also fit 16k and 32k at batch 1. Those points have no baseline rate and contribute no speedup to the mean.

The paired run used UltraChat `train_sft`, seed 42, one discarded warm-up per side at each point and three interleaved repeats per side. Each launch trained for 25 steps. All required checks passed. [Full results and memory measurements](artifacts/inkling2-mini/report.txt)

## What changed

Inkling reuses its middle layers across loop passes. We moved expert scheduling onto the GPU, kept frozen weights packed and replayed checkpointed calls with CUDA graphs. The memory planner retains activations for calls that save the most recompute time per byte. Tiled relative attention, fused residual and gate operations, and chunked cross-entropy reduce intermediate storage.

The expert forward uses NVFP4 or MXFP8 where the release specifies quantized activations. Eligible expert input gradients use MXFP8. These choices change rounding. At 4k batch 1, peak allocation rose from 66.7 to 71.7 GiB. We measured single-GPU LoRA only.

## Reproduce the 4k point

Run in a clean checkout on the Halo Blackwell 1.3.0 image, on the base commit and on this branch. A cold launch takes under two minutes on one RTX PRO 6000.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1 --root /tmp/inkling-reference
```

## Prior work and platforms

The implementation builds on Halo, PyTorch CUDA graphs, Triton, FlashAttention-2, Four Over Six scaling and Liger's fused linear cross-entropy. Modal provided the RTX PRO 6000 for development and the paired sweep.

## Acknowledgment

- Rules read and accepted by: @dshah3, 2026-12-05
