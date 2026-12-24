"""Analysis and summary generation for quant_algorithm_exploration stages."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

ROOT_DEFAULT = "/data/experiments/quant_algorithm_exploration"
GS = [16, 32, 64]
GRAN_ORDER = ["matrix", "row", "chunk_512", "chunk_256", "chunk_128", "chunk_64", "base_block"]


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("\n")
        return
    if fields is None:
        fields = []
        seen = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def _f(v, default=float("nan")):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"count": 0}
    return {
        "count": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
        "min": float(a.min()), "max": float(a.max()),
    }


def _key_base(r):
    return (int(r["layer"]), int(r["expert"]), r["projection"])


def _key_full(r):
    return (int(r["layer"]), int(r["expert"]), r["projection"], r["group_size"], r["selection_granularity"])


def load_stage(stage_dir):
    rows = _read_csv(os.path.join(stage_dir, "exploration_results.csv"))
    brows = _read_csv(os.path.join(stage_dir, "block_level_stats.csv"))
    return rows, brows


def analyze_stage(stage, stage_dir, rows, brows):
    # baselines lookup
    fixed_lookup = {}
    fixed_by_key = defaultdict(list)
    for r in rows:
        if r["method"] in ("fixed_int4", "fixed_fp4"):
            key = (int(r["layer"]), int(r["expert"]), r["projection"], r["method"], int(r["group_size"]))
            fixed_lookup[key] = _f(r["relative_l2_percent"])
            fixed_by_key[(r["method"], int(r["group_size"]))].append(_f(r["relative_l2_percent"]))
    fixed_int4_G32 = {
        (int(r["layer"]), int(r["expert"]), r["projection"]): _f(r["relative_l2_percent"])
        for r in rows if r["method"] == "fixed_int4" and int(r["group_size"]) == 32
    }
    matrix_mixed = {}
    for r in rows:
        if r["method"].startswith("ordinary_mixed_") and r["selection_granularity"] == "matrix":
            key = (int(r["layer"]), int(r["expert"]), r["projection"], r["scale_mode"], int(r["group_size"]))
            matrix_mixed[key] = _f(r["relative_l2_percent"])

    # 1) fixed summary
    fixed_rows = []
    for (method, G), vals in sorted(fixed_by_key.items()):
        st = _stats(vals)
        # storage from first row
        rr = [r for r in rows if r["method"] == method and int(r["group_size"]) == G][0]
        fixed_rows.append({"method": method, "scale_mode": "standard", "group_size": G, **st,
                           "bits_per_weight": _f(rr["theoretical_bits_per_weight"]),
                           "total_storage_bytes": _f(rr["total_storage_bytes"]),
                           "format_metadata_bytes": _f(rr["format_metadata_bytes"])})
    _write_csv(os.path.join(stage_dir, "fixed_summary.csv"), fixed_rows)

    # 2) ordinary mixed summary
    mixed_groups = defaultdict(list)
    for r in rows:
        if r["method"].startswith("ordinary_mixed_"):
            mixed_groups[(r["scale_mode"], int(r["group_size"]), r["selection_granularity"])].append(r)
    mixed_rows = []
    for (mode, G, gran), rs in sorted(mixed_groups.items()):
        vals = [_f(r["relative_l2_percent"]) for r in rs]
        st = _stats(vals)
        gain_fix = []
        gain_fix32 = []
        gain_mat = []
        for r in rs:
            k = _key_base(r)
            base = fixed_lookup.get((*k, "fixed_int4", G))
            if base is not None:
                gain_fix.append(base - _f(r["relative_l2_percent"]))
            base32 = fixed_int4_G32.get(k)
            if base32 is not None:
                gain_fix32.append(base32 - _f(r["relative_l2_percent"]))
            bm = matrix_mixed.get((*k, mode, G))
            if bm is not None:
                gain_mat.append(bm - _f(r["relative_l2_percent"]))
        aliases = sorted(set(a for r in rs for a in str(r.get("granularity_aliases", "")).split("|") if a))
        mixed_rows.append({
            "method": rs[0]["method"], "scale_mode": mode, "group_size": G,
            "selection_granularity": gran, "granularity_aliases": "|".join(aliases),
            **st,
            "mean_fp4_weight_fraction": float(np.mean([_f(r["fp4_weight_fraction"]) for r in rs])),
            "mean_fp4_unit_fraction": float(np.mean([_f(r["fp4_unit_fraction"]) for r in rs])),
            "bits_per_weight": float(np.mean([_f(r["theoretical_bits_per_weight"]) for r in rs])),
            "total_storage_bytes": float(np.mean([_f(r["total_storage_bytes"]) for r in rs])),
            "total_metadata_bytes": float(np.mean([_f(r["total_metadata_bytes"]) for r in rs])),
            "format_metadata_bytes": float(np.mean([_f(r["format_metadata_bytes"]) for r in rs])),
            "format_metadata_bits_per_weight": float(np.mean([_f(r["format_metadata_bits_per_weight"]) for r in rs])),
            "gain_vs_fixed_int4_sameG_pp": float(np.mean(gain_fix)) if gain_fix else "",
            "gain_vs_fixed_int4_G32_pp": float(np.mean(gain_fix32)) if gain_fix32 else "",
            "gain_vs_matrix_mixed_sameG_pp": float(np.mean(gain_mat)) if gain_mat else "",
        })
    _write_csv(os.path.join(stage_dir, "mixed_summary.csv"), mixed_rows)

    # 3) sign bit reuse summary
    om_ind_lookup = {}
    for r in rows:
        if r["method"] == "ordinary_mixed_independent":
            om_ind_lookup[_key_full(r)] = _f(r["relative_l2_percent"])
    sb_groups = defaultdict(list)
    for r in rows:
        if r["method"] == "sign_bit_reuse_mixed":
            sb_groups[(int(r["group_size"]), r["selection_granularity"])].append(r)
    sb_rows = []
    for (G, gran), rs in sorted(sb_groups.items()):
        vals = [_f(r["relative_l2_percent"]) for r in rs]
        st = _stats(vals)
        gains = []
        for r in rs:
            b = fixed_lookup.get((*_key_base(r), "fixed_int4", G))
            if b is not None:
                gains.append(b - _f(r["relative_l2_percent"]))
        diff_om = [abs(_f(r["relative_l2_percent"]) - om_ind_lookup.get(_key_full(r), float("nan"))) for r in rs
                   if _key_full(r) in om_ind_lookup]
        gain32 = []
        for r in rs:
            b32 = fixed_int4_G32.get(_key_base(r))
            if b32 is not None:
                gain32.append(b32 - _f(r["relative_l2_percent"]))
        verified = [r for r in rs if str(r.get("pack_unpack_match", "")).lower() == "true"]
        pyverified = [r for r in rs if str(r.get("python_ref_match", "")).lower() == "true"]
        sb_rows.append({
            "method": "sign_bit_reuse_mixed", "scale_mode": "amax_derived", "group_size": G,
            "selection_granularity": gran, **st,
            "mean_fp4_weight_fraction": float(np.mean([_f(r["fp4_weight_fraction"]) for r in rs])),
            "mean_fp4_unit_fraction": float(np.mean([_f(r["fp4_unit_fraction"]) for r in rs])),
            "bits_per_weight": float(np.mean([_f(r["theoretical_bits_per_weight"]) for r in rs])),
            "block_scale_bytes": float(np.mean([_f(r["block_scale_bytes"]) for r in rs])),
            "matrix_scale_bytes": float(np.mean([_f(r["matrix_scale_bytes"]) for r in rs])),
            "format_metadata_bytes": float(np.mean([_f(r["format_metadata_bytes"]) for r in rs])),
            "format_metadata_bits_per_weight": float(np.mean([_f(r["format_metadata_bits_per_weight"]) for r in rs])),
            "total_metadata_bytes": float(np.mean([_f(r["total_metadata_bytes"]) for r in rs])),
            "total_storage_bytes": float(np.mean([_f(r["total_storage_bytes"]) for r in rs])),
            "pack_bytes_per_block": rs[0].get("pack_bytes_per_block", ""),
            "pack_unpack_verified_rows": len(verified),
            "pack_unpack_match_all": len(verified) == len(rs) if rs else False,
            "pack_unpack_max_abs_diff": max([_f(r.get("pack_unpack_max_abs_diff", 0)) for r in verified], default=""),
            "python_ref_verified_rows": len(pyverified),
            "python_ref_match_all": len(pyverified) == len(rs) if pyverified else "",
            "numeric_diff_vs_ordinary_independent_max": max(diff_om) if diff_om else "",
            "gain_vs_fixed_int4_sameG_pp": float(np.mean(gains)) if gains else "",
            "gain_vs_fixed_int4_G32_pp": float(np.mean(gain32)) if gain32 else "",
        })
    _write_csv(os.path.join(stage_dir, "signbit_summary.csv"), sb_rows)

    # 4) adaptive summary
    ad_groups = defaultdict(list)
    for r in rows:
        if r["method"].startswith("adaptive_group_size_"):
            ad_groups[(r["element_format"], r["selection_granularity"], _f(r["lambda"]))].append(r)
    ad_rows = []
    for (fmt, unit, lam), rs in sorted(ad_groups.items()):
        st = _stats([_f(r["relative_l2_percent"]) for r in rs])
        gain32, gain16 = [], []
        fixed_name = "fixed_int4" if fmt == "int4_signed" else "fixed_fp4"
        for r in rs:
            k = _key_base(r)
            b32 = fixed_lookup.get((*k, fixed_name, 32))
            b16 = fixed_lookup.get((*k, fixed_name, 16))
            if b32 is not None:
                gain32.append(b32 - _f(r["relative_l2_percent"]))
            if b16 is not None:
                gain16.append(b16 - _f(r["relative_l2_percent"]))
        ad_rows.append({
            "method": rs[0]["method"], "element_format": fmt, "unit_granularity": unit,
            "lambda": lam, **st,
            "bits_per_weight": float(np.mean([_f(r["theoretical_bits_per_weight"]) for r in rs])),
            "total_metadata_bytes": float(np.mean([_f(r["total_metadata_bytes"]) for r in rs])),
            "total_storage_bytes": float(np.mean([_f(r["total_storage_bytes"]) for r in rs])),
            "mean_chosen_G16_fraction": float(np.mean([_f(r["chosen_G16_fraction"]) for r in rs])),
            "mean_chosen_G32_fraction": float(np.mean([_f(r["chosen_G32_fraction"]) for r in rs])),
            "mean_chosen_G64_fraction": float(np.mean([_f(r["chosen_G64_fraction"]) for r in rs])),
            "gain_vs_fixed_same_format_G32_pp": float(np.mean(gain32)) if gain32 else "",
            "gain_vs_fixed_same_format_G16_pp": float(np.mean(gain16)) if gain16 else "",
        })
    _write_csv(os.path.join(stage_dir, "adaptive_summary.csv"), ad_rows)

    # 5) outlier summary
    oa_groups = defaultdict(list)
    for r in rows:
        if r["method"].startswith("outlier_aware_int4_"):
            oa_groups[(r["method"], int(r["group_size"]))].append(r)
    oa_rows = []
    for (method, G), rs in sorted(oa_groups.items()):
        st = _stats([_f(r["relative_l2_percent"]) for r in rs])
        gains = []
        for r in rs:
            b = fixed_lookup.get((*_key_base(r), "fixed_int4", G))
            if b is not None:
                gains.append(b - _f(r["relative_l2_percent"]))
        oa_rows.append({
            "method": method, "group_size": G, **st,
            "bits_per_weight": float(np.mean([_f(r["theoretical_bits_per_weight"]) for r in rs])),
            "total_metadata_bytes": float(np.mean([_f(r["total_metadata_bytes"]) for r in rs])),
            "total_storage_bytes": float(np.mean([_f(r["total_storage_bytes"]) for r in rs])),
            "format_metadata_bytes": float(np.mean([_f(r["format_metadata_bytes"]) for r in rs])),
            "gain_vs_fixed_int4_sameG_pp": float(np.mean(gains)) if gains else "",
        })
    _write_csv(os.path.join(stage_dir, "outlier_summary.csv"), oa_rows)

    # Unified comparison across method families
    unified = []
    for r in fixed_rows:
        unified.append({
            "family": "fixed", "method": r["method"], "element_format": "int4_signed" if "int4" in r["method"] else "e2m1",
            "scale_mode": r["scale_mode"], "group_size": r["group_size"],
            "selection_granularity": "fixed", "lambda": "", "n": r["count"],
            "mean": r["mean"], "median": r["median"], "p95": r["p95"], "p99": r["p99"], "max": r["max"],
            "bits_per_weight": r["bits_per_weight"], "total_metadata_bytes": "",
            "total_storage_bytes": r["total_storage_bytes"], "format_metadata_bytes": r["format_metadata_bytes"],
            "gain_vs_fixed_int4_sameG_pp": (
                0.0 if "int4" in r["method"]
                else ([x["mean"] for x in fixed_rows if x["method"] == "fixed_int4" and x["group_size"] == r["group_size"]][0] - r["mean"])
            ),
            "gain_vs_fixed_int4_G32_pp": "", "fp4_weight_fraction": 0.0 if "int4" in r["method"] else 1.0,
        })
    for r in mixed_rows:
        unified.append({
            "family": "ordinary_mixed", "method": r["method"], "element_format": "mixed",
            "scale_mode": r["scale_mode"], "group_size": r["group_size"],
            "selection_granularity": r["selection_granularity"], "lambda": "", "n": r["count"],
            "mean": r["mean"], "median": r["median"], "p95": r["p95"], "p99": r["p99"], "max": r["max"],
            "bits_per_weight": r["bits_per_weight"], "total_metadata_bytes": r["total_metadata_bytes"],
            "total_storage_bytes": r["total_storage_bytes"], "format_metadata_bytes": r["format_metadata_bytes"],
            "gain_vs_fixed_int4_sameG_pp": r["gain_vs_fixed_int4_sameG_pp"],
            "gain_vs_fixed_int4_G32_pp": r["gain_vs_fixed_int4_G32_pp"],
            "fp4_weight_fraction": r["mean_fp4_weight_fraction"],
        })
    for r in sb_rows:
        unified.append({
            "family": "sign_bit_reuse", "method": "sign_bit_reuse_mixed", "element_format": "mixed",
            "scale_mode": "amax_derived", "group_size": r["group_size"],
            "selection_granularity": r["selection_granularity"], "lambda": "", "n": r["count"],
            "mean": r["mean"], "median": r["median"], "p95": r["p95"], "p99": r["p99"], "max": r["max"],
            "bits_per_weight": r["bits_per_weight"], "total_metadata_bytes": r["total_metadata_bytes"],
            "total_storage_bytes": r["total_storage_bytes"], "format_metadata_bytes": r["format_metadata_bytes"],
            "gain_vs_fixed_int4_sameG_pp": r["gain_vs_fixed_int4_sameG_pp"],
            "gain_vs_fixed_int4_G32_pp": r["gain_vs_fixed_int4_G32_pp"],
            "fp4_weight_fraction": r["mean_fp4_weight_fraction"],
        })
    for r in ad_rows:
        unified.append({
            "family": "adaptive_group_size", "method": r["method"], "element_format": r["element_format"],
            "scale_mode": "independent", "group_size": "adaptive",
            "selection_granularity": r["unit_granularity"], "lambda": r["lambda"], "n": r["count"],
            "mean": r["mean"], "median": r["median"], "p95": r["p95"], "p99": r["p99"], "max": r["max"],
            "bits_per_weight": r["bits_per_weight"], "total_metadata_bytes": r["total_metadata_bytes"],
            "total_storage_bytes": r["total_storage_bytes"], "format_metadata_bytes": "",
            "gain_vs_fixed_int4_sameG_pp": "",
            "gain_vs_fixed_int4_G32_pp": r["gain_vs_fixed_same_format_G32_pp"] if r["element_format"] == "int4_signed" else "",
            "fp4_weight_fraction": "",
            "chosen_G16_fraction": r["mean_chosen_G16_fraction"],
            "chosen_G32_fraction": r["mean_chosen_G32_fraction"],
            "chosen_G64_fraction": r["mean_chosen_G64_fraction"],
        })
    for r in oa_rows:
        unified.append({
            "family": "outlier_aware_int4", "method": r["method"], "element_format": "int4_signed",
            "scale_mode": "standard", "group_size": r["group_size"],
            "selection_granularity": "fixed", "lambda": "", "n": r["count"],
            "mean": r["mean"], "median": r["median"], "p95": r["p95"], "p99": r["p99"], "max": r["max"],
            "bits_per_weight": r["bits_per_weight"], "total_metadata_bytes": r["total_metadata_bytes"],
            "total_storage_bytes": r["total_storage_bytes"], "format_metadata_bytes": r["format_metadata_bytes"],
            "gain_vs_fixed_int4_sameG_pp": r["gain_vs_fixed_int4_sameG_pp"],
            "gain_vs_fixed_int4_G32_pp": "", "fp4_weight_fraction": 0.0,
        })
    _write_csv(os.path.join(stage_dir, "unified_comparison.csv"), unified)

    # 6) layer/projection summary + per-row gains for all non-fixed rows
    lp_groups = defaultdict(list)
    for r in rows:
        if r["method"] in ("fixed_int4", "fixed_fp4"):
            continue
        k = _key_base(r)
        rel = _f(r["relative_l2_percent"])
        g32 = fixed_int4_G32.get(k)
        g_same = fixed_lookup.get((*k, "fixed_int4", int(r["group_size"]))) if str(r["group_size"]).isdigit() else None
        lp_groups[(
            r["method"], r["scale_mode"], r["element_format"], r["group_size"],
            r["selection_granularity"], r.get("lambda", ""), int(r["layer"]), r["projection"]
        )].append((rel, g32 - rel if g32 is not None else None,
                   g_same - rel if g_same is not None else None,
                   _f(r.get("fp4_weight_fraction", 0.0), 0.0)))
    lp_rows = []
    for key, items in sorted(lp_groups.items()):
        method, smode, efmt, G, gran, lam, layer, proj = key
        rels = [x[0] for x in items]
        g32 = [x[1] for x in items if x[1] is not None]
        gs = [x[2] for x in items if x[2] is not None]
        lp_rows.append({
            "method": method, "scale_mode": smode, "element_format": efmt,
            "group_size": G, "selection_granularity": gran, "lambda": lam,
            "layer": layer, "projection": proj, "count": len(items),
            "mean_relative_l2_percent": float(np.mean(rels)),
            "gain_vs_fixed_int4_G32_pp": float(np.mean(g32)) if g32 else "",
            "gain_vs_fixed_int4_sameG_pp": float(np.mean(gs)) if gs else "",
            "mean_fp4_weight_fraction": float(np.mean([x[3] for x in items])),
        })
    _write_csv(os.path.join(stage_dir, "layer_projection_summary.csv"), lp_rows)

    # 7) block-level analysis summary
    block_summary = []
    for G in GS:
        sub = [r for r in brows if int(r["group_size"]) == G]
        if not sub:
            continue
        n_mat = len(sub)
        total_blocks = sum(int(r["n_blocks"]) for r in sub)
        total_fp4 = sum(int(r["fp4_blocks"]) for r in sub)
        fp4_blocks_arr = np.array([int(r["fp4_blocks"]) for r in sub], dtype=np.float64)
        nblocks_arr = np.array([int(r["n_blocks"]) for r in sub], dtype=np.float64)
        gains_arr = np.array([_f(r["total_gain_ss"]) for r in sub], dtype=np.float64)
        ratio_fp4 = np.array([_f(r["mean_ratio_fp4"]) for r in sub])
        ratio_i4 = np.array([_f(r["mean_ratio_int4"]) for r in sub])
        gaps = np.array([_f(r["ratio_gap_fp4_minus_int4"]) for r in sub])
        pear = np.array([_f(r["pearson_ratio_gain"]) for r in sub])
        spear = np.array([_f(r["spearman_ratio_gain"]) for r in sub])
        def weighted_ratio(ratios, weights):
            valid = np.isfinite(ratios) & (weights > 0)
            if weights[valid].sum() <= 0:
                return float("nan")
            return float((ratios[valid] * weights[valid]).sum() / weights[valid].sum())
        w_ratio_fp4 = weighted_ratio(ratio_fp4, fp4_blocks_arr)
        w_ratio_i4 = weighted_ratio(ratio_i4, nblocks_arr - fp4_blocks_arr)
        total_gain = float(gains_arr.sum())
        def weighted_top(col):
            vals = np.array([_f(r[col]) for r in sub])
            return float((vals * gains_arr).sum() / total_gain) if total_gain > 0 else float("nan")
        block_summary.append({
            "group_size": G, "n_matrices": n_mat, "total_blocks": total_blocks,
            "total_fp4_blocks": total_fp4,
            "weighted_fp4_block_fraction": total_fp4 / total_blocks if total_blocks else 0.0,
            "mean_fp4_block_fraction": float((fp4_blocks_arr / nblocks_arr).mean()),
            "weighted_mean_ratio_fp4": w_ratio_fp4,
            "weighted_mean_ratio_int4": w_ratio_i4,
            "weighted_ratio_gap_fp4_minus_int4": w_ratio_fp4 - w_ratio_i4,
            "mean_ratio_gap_per_matrix": float(np.nanmean(gaps)),
            "median_ratio_gap_per_matrix": float(np.nanmedian(gaps)),
            "mean_pearson_ratio_gain": float(np.nanmean(pear)),
            "median_pearson_ratio_gain": float(np.nanmedian(pear)),
            "mean_spearman_ratio_gain": float(np.nanmean(spear)),
            "median_spearman_ratio_gain": float(np.nanmedian(spear)),
            "weighted_top1_gain_share": weighted_top("top1_gain_share"),
            "weighted_top5_gain_share": weighted_top("top5_gain_share"),
            "weighted_top10_gain_share": weighted_top("top10_gain_share"),
            "mean_top1_gain_share": float(np.mean([_f(r["top1_gain_share"]) for r in sub])),
            "mean_top5_gain_share": float(np.mean([_f(r["top5_gain_share"]) for r in sub])),
            "mean_top10_gain_share": float(np.mean([_f(r["top10_gain_share"]) for r in sub])),
            "total_gain_ss": total_gain,
        })
    _write_csv(os.path.join(stage_dir, "block_level_fp4_analysis.csv"), block_summary)

    # 8) key answers JSON / precision curve
    key = {}
    # helper mean from mixed summary
    def _mixed_mean(mode, G, gran):
        for r in mixed_rows:
            if r["scale_mode"] == mode and int(r["group_size"]) == G and r["selection_granularity"] == gran:
                return r
        return None
    def _fixed_mean(method, G):
        for r in fixed_rows:
            if r["method"] == method and int(r["group_size"]) == G:
                return r["mean"]
        return None
    g32_block = _mixed_mean("independent", 32, "base_block")
    g16_i4 = _fixed_mean("fixed_int4", 16)
    g64_block = _mixed_mean("independent", 64, "chunk_64")  # G64 base_block dedup canonical name chunk_64
    if g64_block is None:
        g64_block = _mixed_mean("independent", 64, "base_block")
    g32_i4 = _fixed_mean("fixed_int4", 32)
    key["g32_block_mixed_vs_g16_int4"] = {
        "g32_block_mixed_mean": g32_block["mean"] if g32_block else None,
        "g16_int4_mean": g16_i4,
        "delta_pp": (g32_block["mean"] - g16_i4) if g32_block and g16_i4 is not None else None,
        "reaches_g16_int4": (g32_block["mean"] <= g16_i4) if g32_block and g16_i4 is not None else None,
    }
    key["g64_block_mixed_vs_g32_int4"] = {
        "g64_block_mixed_mean": g64_block["mean"] if g64_block else None,
        "g32_int4_mean": g32_i4,
        "delta_pp": (g64_block["mean"] - g32_i4) if g64_block and g32_i4 is not None else None,
        "reaches_g32_int4": (g64_block["mean"] <= g32_i4) if g64_block and g32_i4 is not None else None,
    }
    # precision curve matrix -> base block per G
    curve_rows = []
    for mode in ["independent", "shared"]:
        for G in GS:
            base_gran = "chunk_64" if G == 64 else "base_block"
            mm = _mixed_mean(mode, G, "matrix")
            if not mm:
                continue
            base_rel = mm["mean"]
            for gran in sorted({r["selection_granularity"] for r in mixed_rows
                                if r["scale_mode"] == mode and int(r["group_size"]) == G}):
                r = _mixed_mean(mode, G, gran)
                if not r:
                    continue
                curve_rows.append({
                    "scale_mode": mode, "group_size": G, "selection_granularity": gran,
                    "granularity_aliases": r["granularity_aliases"],
                    "mean_relative_l2_percent": r["mean"],
                    "gain_vs_matrix_mixed_pp": base_rel - r["mean"],
                    "gain_vs_fixed_int4_sameG_pp": r["gain_vs_fixed_int4_sameG_pp"],
                    "p95": r["p95"], "p99": r["p99"], "max": r["max"],
                    "bits_per_weight": r["bits_per_weight"],
                    "format_metadata_bits_per_weight": r["format_metadata_bits_per_weight"],
                    "mean_fp4_weight_fraction": r["mean_fp4_weight_fraction"],
                })
    _write_csv(os.path.join(stage_dir, "mixed_precision_curve.csv"), curve_rows)
    # benefit per G
    key["mixed_gain_by_group_size_independent_block"] = {}
    for G in GS:
        base_gran = "chunk_64" if G == 64 else "base_block"
        r = _mixed_mean("independent", G, base_gran)
        if r:
            key["mixed_gain_by_group_size_independent_block"][str(G)] = {
                "mean": r["mean"],
                "gain_vs_fixed_int4_sameG_pp": r["gain_vs_fixed_int4_sameG_pp"],
                "gain_vs_matrix_mixed_sameG_pp": r["gain_vs_matrix_mixed_sameG_pp"],
                "bits_per_weight": r["bits_per_weight"],
                "mean_fp4_weight_fraction": r["mean_fp4_weight_fraction"],
            }
    key["block_level"] = block_summary
    key["signbit_validation"] = {}
    if stage == "validation":
        sb_all = [r for r in rows if r["method"] == "sign_bit_reuse_mixed"]
        pack_ok = [r for r in sb_all if str(r.get("pack_unpack_match", "")).lower() == "true"]
        py_ok = [r for r in sb_all if str(r.get("python_ref_match", "")).lower() == "true"]
        diff_om = []
        for r in sb_all:
            o = om_ind_lookup.get(_key_full(r))
            if o is not None:
                diff_om.append(abs(_f(r["relative_l2_percent"]) - o))
        key["signbit_validation"] = {
            "rows": len(sb_all),
            "pack_unpack_verified_rows": len(pack_ok),
            "pack_unpack_all_match": len(pack_ok) == len(sb_all),
            "pack_unpack_max_abs_diff": max([_f(r.get("pack_unpack_max_abs_diff", 0)) for r in sb_all], default=None),
            "python_ref_verified_rows": len(py_ok),
            "python_ref_all_match": len(py_ok) == len(sb_all),
            "python_ref_max_abs_diff": max([_f(r.get("python_ref_max_abs_diff", 0)) for r in sb_all], default=None),
            "numeric_equal_to_ordinary_independent_rows": len(diff_om),
            "numeric_diff_max": max(diff_om) if diff_om else None,
            "block_bytes_by_G": {str(G): (G // 2 + 1) for G in GS},
        }
        # fixed baseline check vs Issue89/ablation values
        expected = {
            ("fixed_fp4", 16): 8.805573935565134, ("fixed_fp4", 32): 9.55749728304044,
            ("fixed_fp4", 64): 10.146631737719664,
            ("fixed_int4", 16): 8.101520785068976, ("fixed_int4", 32): 9.26635234911444,
            ("fixed_int4", 64): 10.287281106595316,
        }
        checks = {}
        for r in fixed_rows:
            keyname = f"{r['method']}_G{r['group_size']}"
            exp = expected.get((r["method"], int(r["group_size"])))
            checks[keyname] = {
                "mean": r["mean"], "expected_previous": exp,
                "abs_diff": abs(r["mean"] - exp) if exp is not None else None,
                "match_1e-8": (abs(r["mean"] - exp) < 1e-8) if exp is not None else None,
            }
        key["fixed_baseline_consistency"] = checks
    with open(os.path.join(stage_dir, "key_answers.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, ensure_ascii=False)
    print(f"[analyze] stage={stage} fixed={len(fixed_rows)} mixed={len(mixed_rows)} "
          f"signbit={len(sb_rows)} adaptive={len(ad_rows)} outlier={len(oa_rows)} "
          f"layerproj={len(lp_rows)} block={len(block_summary)}")
    print("[analyze] key answers:", json.dumps(key, indent=2, ensure_ascii=False)[:4000])
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["validation", "main", "all"])
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    args = ap.parse_args()
    root = args.out_root
    if args.stage in ("validation", "all"):
        d = os.path.join(root, "results", "validation_36")
        rows, brows = load_stage(d)
        analyze_stage("validation", d, rows, brows)
    if args.stage in ("main", "all"):
        d = os.path.join(root, "results", "main_960")
        rows, brows = load_stage(d)
        analyze_stage("main", d, rows, brows)


if __name__ == "__main__":
    main()
