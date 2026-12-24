# Quantization Experiments (Issue #89 follow-up)

This branch (`exp/quantization-exploration`) keeps the experiment code, unit
tests, configs, summaries, and small result summaries for the offline weight
quantization research on Qwen4-35B-A3B.

Raw per-matrix results, full logs, and figures remain on the experiment server
under `/data/experiments/` and are intentionally not committed here because of
their size.

## Contents

- `issue89_weight_quant/` — Issue #89 reproduction, extended 960-matrix
  evaluation, group-size ablation, robustness checks, near-tie classification
  checks, and the full all-256-expert within-layer scan.
- `quant_algorithm_exploration/` — fine-grained Mixed INT4/FP4, Adaptive Group
  Size, Outlier-aware INT4, and Sign-bit Reuse Mixed INT4/FP4 real CPU
  pack/unpack exploration.

## Scope

All experiments are offline weight QDQ / packing simulations on CPU. No
activation replay, Local Hessian, whole-model inference, or GPU performance was
evaluated at this stage. Sign-bit Reuse is a custom encoding that removes extra
format-tag storage; it does not improve numerical accuracy over ordinary mixed
format and is not claimed to be standard MXFP4 or natively supported.
