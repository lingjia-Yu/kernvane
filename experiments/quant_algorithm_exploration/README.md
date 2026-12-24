# Quantization Algorithm Exploration (Issue #89 follow-up)

Independent experiment directory for offline quantization algorithm screening.
The previous `/data/experiments/issue89_weight_quant/` directory and its original
data are left unchanged.

## Directions

1. **Fine-grained Mixed INT4/FP4** — group sizes G16/G32/G64, selection
   granularity matrix/row/512/256/128/64/base-block, E4M3 + FP32 matrix scale,
   five candidates, independent vs shared matrix scale.
2. **Adaptive Group Size** — per selection unit (row or 256-weight chunk) choose
   G16/G32/G64 under `cost = unit_relative_l2 + lambda * (8/G)`; Pareto points
   reported over lambda.
3. **Outlier-aware INT4** — (a) extended E4M3 clipping scale search (13
   candidates down to r=0.25); (b) sparse top-k outlier residual kept in BF16
   (k=1,2) with INT4 on remaining weights and theoretical side-metadata cost.
4. **Sign-bit Reuse Mixed INT4/FP4 Encoding** — real CPU pack/unpack. Each block
   has G/2 weight bytes + 1 scale/format byte (G32=17 bytes, G16=9, G64=33).
   Scale byte: bit7=format tag (0=INT4, 1=E2M1 FP4), bits6..0=non-negative
   E4M3FN code. Nibble order: even index low nibble, odd index high nibble.
   Store one FP32 matrix absmax and recover format-specific matrix scale via
   tag/qmax (numerically identical to independent candidates).

## Layout

- Core result summary: [summary.md](summary.md)

```
quant_algorithm_exploration/
    README.md
    summary.md
    configs/
    src/
        explore_core.py
        sign_bit_codec.py
        run_exploration.py
        analyze_exploration.py
        plot_exploration.py
    tests/
        test_explore.py
    results/
        validation_36/
        main_960/
    figures/
    logs/
```

## Commands

```bash
cd /data/experiments/quant_algorithm_exploration
source /data/kernvane-env/bin/activate
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data/experiments/quant_algorithm_exploration/src

python -m unittest discover -s tests -v

# 36-matrix validation (full configs, pack/unpack + independent Python reference check)
python -u src/run_exploration.py --stage validation --workers 12

# 960-matrix main comparison
python -u src/run_exploration.py --stage main --workers 12

python src/analyze_exploration.py --stage validation
python src/analyze_exploration.py --stage main

MPLBACKEND=Agg PYTHONPATH=/data/experiments/issue89_weight_quant/.pydeps:$PWD/src \
  /opt/conda/bin/python3 src/plot_exploration.py
```

The runner reuses `Qwen4BF16Reader` from the previous experiment only for reading
the original BF16 checkpoint and writing new results only into this new directory.

## Notes and caveats

- This is offline weight QDQ / packing exploration only; no activation replay,
  Local Hessian, whole-model inference, or GPU performance is run here.
- Sign-bit Reuse does **not** improve numerical accuracy over ordinary Mixed
  Format; it only removes the extra block format-tag storage by reusing the
  unused sign bit of the non-negative E4M3FN scale byte. It is a custom encoding
  and not standard MXFP4; no native hardware support claim is made.
- Theoretical storage costs are logical bits/bytes per matrix; they do not model
  GPU alignment/padding/workspace.
