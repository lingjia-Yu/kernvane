# Quantization Algorithm Exploration — Core Results

Directory: `/data/experiments/quant_algorithm_exploration`
Scope: offline weight QDQ / packing only. No activation replay, Local Hessian,
whole-model inference, or GPU performance yet. Previous
`/data/experiments/issue89_weight_quant/` directory left unchanged.

## 1. Correctness validation (36 matrices, 3,312 config rows)

- Fixed baseline means exactly match previous Issue #89/ablation results
  (abs diff 0.0 for G16/G32/G64 E2M1 and Signed INT4).
- Sign-bit Reuse real pack/unpack verified on **684/684** sign-bit config rows:
  - `pack_unpack_max_abs_diff = 0.0`
  - independent pure-Python decoder `max_abs_diff = 7.45e-9`
  - numeric difference vs ordinary mixed independent = **0.0**
  - block bytes: G16=9, G32=17, G64=33 (= G/2 weight bytes + 1 scale/tag byte)
  - amax header = 4-byte FP32; format-specific g recovered from tag/qmax.
- Unit tests: 14/14 pass (rounding, codebooks, negative zero, max finite scale
  448 code 0x7E, all 127 scale codes lossless under tag bit7, both formats
  alternating, zero matrix, independent reference decoder, adaptive/outlier).

## 2. Main 960-matrix fixed baselines

| Method | G | Mean (%) | Median (%) | P95 (%) | P99 (%) | Max (%) | bits/weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Signed INT4 | 16 | 8.0421 | 7.9882 | 8.3653 | 8.8545 | 9.8302 | 4.50003 |
| Fixed Signed INT4 | 32 | 9.1712 | 9.0822 | 9.7146 | 10.5465 | 12.1987 | 4.25003 |
| Fixed Signed INT4 | 64 | 10.1447 | 10.0122 | 10.9412 | 12.1820 | 14.8360 | 4.12503 |
| Fixed E2M1 FP4 | 16 | 8.8134 | 8.8153 | 8.8397 | 8.8475 | 8.8521 | 4.50003 |
| Fixed E2M1 FP4 | 32 | 9.5526 | 9.5445 | 9.6037 | 9.7361 | 10.1017 | 4.25003 |
| Fixed E2M1 FP4 | 64 | 10.1202 | 10.0908 | 10.2799 | 10.6794 | 11.6028 | 4.12503 |

## 3. Fine-grained Mixed INT4/FP4 (ordinary mixed)

Independent matrix scales, E4M3 + five candidates:

| G | Selection granularity | Mean (%) | P95 (%) | P99 (%) | Max (%) | FP4 weight % | bits/weight | Tag bytes/matrix | Gain vs fixed INT4 same G (pp) | Gain vs matrix mixed same G (pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | matrix | 8.0382 | 8.3653 | 8.7459 | 8.7912 | 1.25 | 4.50004 | 1 | 0.0039 | 0.0000 |
| 16 | row | 8.0135 | 8.2794 | 8.4539 | 8.6958 | 4.01 | 4.50104 | 128 | 0.0286 | 0.0247 |
| 16 | chunk_256 | 7.9717 | 8.1789 | 8.3300 | 8.5980 | 11.35 | 4.50397 | 512 | 0.0704 | 0.0665 |
| 16 | chunk_128 | 7.9097 | 8.0910 | 8.2276 | 8.5058 | 17.72 | 4.50787 | 1024 | 0.1324 | 0.1285 |
| 16 | chunk_64 | 7.7991 | 7.9532 | 8.0793 | 8.3711 | 23.93 | 4.51569 | 2048 | 0.2430 | 0.2391 |
| 16 | base_block (16) | **7.3782** | 7.4945 | 7.6336 | 7.9541 | 33.06 | 4.56256 | 8192 | **0.6639** | **0.6600** |
| 32 | matrix | 9.1450 | 9.5976 | 9.7361 | 10.1017 | 7.40 | 4.25004 | 1 | 0.0262 | 0.0000 |
| 32 | row | 9.0731 | 9.3873 | 9.5708 | 10.0874 | 15.72 | 4.25104 | 128 | 0.0981 | 0.0718 |
| 32 | chunk_256 | 8.9683 | 9.2254 | 9.4669 | 10.0276 | 26.39 | 4.25397 | 512 | 0.2029 | 0.1767 |
| 32 | chunk_128 | 8.8643 | 9.1031 | 9.3637 | 9.9556 | 30.70 | 4.25787 | 1024 | 0.3069 | 0.2807 |
| 32 | chunk_64 | 8.7099 | 8.9299 | 9.2083 | 9.8311 | 33.77 | 4.26569 | 2048 | 0.4613 | 0.4351 |
| 32 | base_block (32) | **8.4920** | 8.7000 | 8.9974 | 9.6492 | 35.78 | 4.28131 | 4096 | **0.6792** | **0.6529** |
| 64 | matrix | 10.0052 | 10.2799 | 10.6794 | 11.6028 | 42.71 | 4.12504 | 1 | 0.1395 | 0.0000 |
| 64 | row | 9.8759 | 10.1998 | 10.5939 | 11.5987 | 40.81 | 4.12604 | 128 | 0.2688 | 0.1293 |
| 64 | chunk_256 | 9.7137 | 10.0412 | 10.4780 | 11.5652 | 42.53 | 4.12897 | 512 | 0.4310 | 0.2915 |
| 64 | chunk_128 | 9.5803 | 9.9124 | 10.3785 | 11.5077 | 42.36 | 4.13287 | 1024 | 0.5644 | 0.4249 |
| 64 | chunk_64/base_block | **9.3947** | 9.7314 | 10.2236 | 11.4014 | 41.65 | 4.14069 | 2048 | **0.7500** | **0.6105** |

Notes:
- `chunk_512` (gate/up only) and `row`/down overlap are deduplicated; full table
  including shared scale is in `mixed_summary.csv` / `unified_comparison.csv`.
- Shared matrix scale is nearly identical numerically (within ~0.001 pp) and
  uses 4 fewer metadata bytes per matrix than independent (one g instead of two).
- Matrix-level mixed reproduces the previous Oracle mean 9.1450% at G32.

### Answers to specific questions

- **G32 block mixed vs G16 fixed INT4**: 8.4920% vs 8.0421% ->
  **does not reach** G16 INT4 (gap **+0.4500 pp**).
- **G64 block mixed vs G32 fixed INT4**: 9.3947% vs 9.1712% ->
  **does not reach** G32 INT4 (gap **+0.2235 pp**), but close.
- **Which G benefits most from mixed**: absolute gain vs fixed INT4 same G is
  largest at G64 (**0.7500 pp**), then G32 0.6792 pp, G16 0.6639 pp; relative
  error reduction is ~8.3% (G16), ~7.4% (G32), ~7.4% (G64).
- **Granularity saturation**: no plateau before base block. Gains grow all the
  way from matrix to base block; largest single-step jump is 64 -> base block
  for G16 (+0.421 pp) and G32 (+0.218 pp). At 64-weight granularity, retained
  gain fraction is ~36% for G16 and ~67% for G32; G64 base block equals 64.
- **FP4 block preference vs dynamic range**: FP4-selected blocks have clearly
  higher dynamic range (`absmax/mean_abs`) than INT4-selected blocks:
  weighted means G16 3.119 vs 2.489 (gap +0.630), G32 3.536 vs 2.813 (+0.724),
  G64 3.900 vs 3.106 (+0.794). Block-level correlation with gain is positive
  but **much weaker than matrix-level 0.99**: mean Pearson 0.519/0.614/0.703,
  mean Spearman 0.441/0.508/0.596 for G16/G32/G64. Matrix-level 0.99 cannot be
  generalized directly to block level.
- **Gain concentration**: a few blocks contribute most gain; weighted share of
  total gain from top 1% / 5% / 10% blocks:
  G16 18.9% / 48.7% / 69.5%; G32 18.7% / 46.9% / 66.8%;
  G64 18.0% / 43.9% / 62.4%.

### Layer / Projection gains (mixed G32 block independent)

- Gate: mean 8.5293%, gain vs fixed INT4 G32 0.7365 pp
- Up: mean 8.4970%, gain 0.6870 pp
- Down: mean 8.4498%, gain 0.6140 pp
- Layer means range 8.3859% (L31) to 8.7015% (L39), range 0.3157 pp.

## 4. Adaptive Group Size

Using `cost = unit_relative_l2 + lambda * (8/G)` over G16/G32/G64, row or
256-weight units (independent scales). Representative results:

- INT4, row, lambda=0.05: mean 8.9007%, max 9.9055%, bits/weight 4.29183,
  G16/G32/G64 selection fractions = 20.4% / 70.7% / 8.9%;
  gain vs fixed INT4 G32 = 0.2705 pp; max error drops from 12.1987% to 9.9055%.
- INT4, chunk_256, lambda=0.05: mean 8.8123%, max 10.0264%, bits/weight
  4.29463, fractions 27.6% / 46.6% / 25.8%, gain vs fixed INT4 G32 0.3589 pp.
- E2M1 is less favorable: row lambda=0.02 mean 8.8505%, bits/weight 4.47941
  (vs fixed G16 8.8134% at 4.50003).
- Standalone adaptive group size is largely **dominated by fine-grained mixed**
  at similar or lower bits/weight (e.g., mixed G32 block: 8.4920% at
  4.28131 bpw vs adaptive INT4 chunk_256 lambda=0.05: 8.8123% at 4.29463 bpw).
  Not recommended as a standalone candidate yet; possible value only combined
  with mixed formats/outlier handling.

## 5. Outlier-aware INT4

- **OA-Clip** (13-candidate r grid down to 0.25): no meaningful gain; G16/G32
  means identical to five-candidate fixed INT4 (G64 gain 0.00015 pp). The
  existing five E4M3 candidates already cover the same rounded scales for these
  blocks; negative result.
- **OA-Sparse top-k BF16 outlier residual** (G32 main 960; G16/G64 only 36
  validation so far):
  - k=1 G32: mean 7.3275%, median 7.3149%, P95 7.4312%, P99 7.5440%,
    max **7.7120%**, bits/weight **5.00003**, gain vs fixed INT4 G32
    **1.8437 pp**.
  - k=2 G32: mean 6.3554%, median 6.3552%, P95 6.3867%, P99 6.4167%,
    max **6.4578%**, bits/weight **5.75003**, gain **2.8158 pp**.
  - Extra metadata: k*21 bits/block (5-bit index + 16-bit BF16 value); k=1
    adds 0.75 bits/weight at G32, k=2 adds 1.50 bits/weight.
  - 36-matrix validation: G64 k1 mean 8.4832% @4.50003 bpw; G64 k2 7.6079%
    @4.87503 bpw; G16 k1 6.0119% @6.0 bpw; G16 k2 4.8846% @7.0 bpw.
- Strong accuracy/tail improvement, especially useful as a candidate when extra
  side-metadata/storage is acceptable; hardware irregular index/gather costs
  need later investigation.

## 6. Sign-bit Reuse Mixed INT4/FP4 Encoding

- Real CPU pack/unpack implemented; block layout:
  - G16: 8 weight bytes + 1 scale/tag byte = **9 B**
  - G32: 16 weight bytes + 1 scale/tag byte = **17 B**
  - G64: 32 weight bytes + 1 scale/tag byte = **33 B**
- Scale byte: bit7=format tag (0 INT4, 1 E2M1), bits6..0=original non-negative
  E4M3FN code (0..126, NaN 127 rejected); all 127 codes round-trip exactly under
  both tags; max finite scale 448 code 0x7E -> bytes 0x7E / 0xFE lossless.
- Numeric behavior is **identical** to ordinary mixed independent:
  validation 684 rows + main 18,240 rows numeric diff 0.0; pack/unpack match
  max diff 0.0; independent Python reference max diff 7.45e-9.
- Storage benefit only (format tag hidden in existing scale byte + one FP32
  matrix amax instead of two g scales):
  - G16 block: 4.56256 -> **4.50003 bpw**, saving 0.06253 bpw (~8,196 B/matrix)
  - G32 block: 4.28131 -> **4.25003 bpw**, saving 0.03128 bpw (~4,100 B/matrix)
  - G64 block: 4.14069 -> **4.12503 bpw**, saving 0.01566 bpw (~2,052 B/matrix)
  - This makes block-level mixed cost essentially the same bits/weight as
    fixed same-G format (e.g., G32 mixed 8.4920% @4.25003 bpw vs fixed INT4
    G32 9.1712% @4.25003 bpw).
- No numerical accuracy improvement over ordinary mixed; custom encoding, not
  standard MXFP4; no native hardware support or originality claim.

## 7. Candidate screening (preliminary)

1. **Sign-bit Reuse Mixed INT4/FP4, block-level G32 (and G16/G64 variants)** —
   strongest storage/accuracy candidate: block-level mixed gain 0.66-0.75 pp
   over fixed INT4 same G at essentially no extra bits/weight (tag hidden in
   existing scale byte). Numerically equivalent to ordinary block mixed.
2. **Outlier-aware sparse INT4 (k=1 or k=2, G32; G16/G64 pending main-960)** —
   strongest tail/accuracy candidate: k1 mean 7.3275% max 7.712% at 5.0 bpw;
   k2 mean 6.3554% max 6.458% at 5.75 bpw. Needs irregular index/outlier side
   buffer in hardware; tradeoff depends on storage budget.
3. **Adaptive Group Size standalone** — currently not recommended as a top
   standalone candidate; dominated by fine-grained mixed in our initial grid.
   Can be revisited only in combination with mixed format/outlier-aware paths.

## 8. Hardware/C550 implementation notes (preliminary)

- Sign-bit reuse is the most hardware-friendly mixed design: standard packed
  4-bit weights + one tagged 8-bit block scale; decode needs bit7 branch/format
  selection and per-block E4M3 decode. It avoids extra format-tag memory but
  likely requires separate INT4/E2M1 decode paths inside a tile/block kernel;
  no claim of native instruction support yet.
- Outlier-aware sparse k1/k2 needs per-block index + BF16 side buffer and
  scatter/gather control; harder for regular tiled GEMM/kernel pipelines.
- Adaptive Group Size needs variable block-count metadata (2-bit tag + variable
  scale bytes), making kernel tiling/N layout more complex; lower priority
  until a combined algorithm shows clear net benefit.

## 9. Artifacts

- Raw per-matrix results: `results/main_960/exploration_results.csv` (84,480 rows),
  `results/validation_36/exploration_results.csv` (3,312 rows)
- Summaries: `results/main_960/{fixed_summary,mixed_summary,adaptive_summary,
  outlier_summary,signbit_summary,unified_comparison,block_level_fp4_analysis,
  mixed_precision_curve,layer_projection_summary}.csv`, `key_answers.json`
- Validation checks: `results/validation_36/key_answers.json`
- Code/tests: `src/`, `tests/`, `README.md`
- Figures: `figures/fig01_precision_vs_granularity.{png,svg}`,
  `figures/fig02_storage_error_tradeoff.{png,svg}`
