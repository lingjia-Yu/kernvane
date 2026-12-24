"""Analysis for Issue #89 experiments.

Produces:
  results/reproduction/comparison.csv
  results/reproduction/reproduction_checks.json
  results/extended/{layer_summary,projection_summary,expert_summary,
                    summary_stats,worst10,delta_error,mixed_format_oracle,
                    mixed_format_summary,correlation}.csv
  results/ablation/ablation_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"

CORE_METHOD_IDS = ["01", "05", "07", "09", "11", "12"]
PROJ_ORDER = ["gate", "up", "down"]
EXT_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]

FEATURE_COLUMNS = [
    "mean", "std", "rms", "max_abs", "abs_p90", "abs_p95", "abs_p99", "abs_p999",
    "excess_kurtosis", "max_abs_over_rms", "max_abs_over_abs_p99", "zero_ratio",
    "outlier_ratio_3std", "outlier_ratio_5std",
    "block_absmax_over_block_rms_mean", "block_absmax_over_block_rms_p95",
    "block_absmax_over_block_mean_abs_mean", "block_absmax_over_block_mean_abs_p95",
    "zero_block_ratio",
]


def _read_csv(path: str) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def _f(v) -> float:
    return float(v)


def _json_clean(obj):
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def _stats(values: Sequence[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"count": 0}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "std": float(a.std(ddof=0)),  # population std
        "min": float(a.min()),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def _rankdata(a: np.ndarray) -> np.ndarray:
    n = a.size
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    den = math.sqrt(float((xc * xc).sum()) * float((yc * yc).sum()))
    if den == 0.0:
        return float("nan")
    return float((xc * yc).sum() / den)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    return _pearson(_rankdata(x), _rankdata(y))


# ---------------------------------------------------------------------------
# Reproduction (1A)
# ---------------------------------------------------------------------------
def analyze_reproduction(root: str) -> None:
    ref_path = os.path.join(root, "configs", "reference.json")
    with open(ref_path, "r", encoding="utf-8") as f:
        ref = json.load(f)
    rows = _read_csv(os.path.join(root, "results", "reproduction", "reproduction.csv"))
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method_id"]].append(r)

    comp_rows = []
    for mid in [f"{i:02d}" for i in range(1, 12)]:
        mrows = by_method[mid]
        if not mrows:
            continue
        refm = ref["methods"][mid]
        errs = [_f(r["relative_l2_percent"]) for r in mrows]
        def _proj_mean(p):
            return float(np.mean([_f(r["relative_l2_percent"]) for r in mrows if r["projection"] == p]))
        worst = max(mrows, key=lambda r: _f(r["relative_l2_percent"]))
        mean_v = float(np.mean(errs))
        comp_rows.append({
            "method_id": mid,
            "method": f"{mid}_{refm['name']}",
            "original_mean": refm["original_mean_percent"],
            "reproduced_mean": mean_v,
            "abs_diff_pp": abs(mean_v - refm["original_mean_percent"]),
            "mean_diff_pp": mean_v - refm["original_mean_percent"],
            "gate_mean": _proj_mean("gate"),
            "up_mean": _proj_mean("up"),
            "down_mean": _proj_mean("down"),
            "original_gate_mean": refm["original_gate_percent"],
            "original_up_mean": refm["original_up_percent"],
            "original_down_mean": refm["original_down_percent"],
            "worst_error": _f(worst["relative_l2_percent"]),
            "worst_layer": int(worst["layer"]),
            "worst_expert": int(worst["expert"]),
            "worst_projection": worst["projection"],
            "original_worst_error": refm["original_worst_percent"],
            "within_0p01_pp": abs(mean_v - refm["original_mean_percent"]) < 0.01,
        })
    comp_fields = [
        "method_id", "method", "original_mean", "reproduced_mean", "abs_diff_pp",
        "mean_diff_pp", "gate_mean", "up_mean", "down_mean", "original_gate_mean",
        "original_up_mean", "original_down_mean", "worst_error", "worst_layer",
        "worst_expert", "worst_projection", "original_worst_error", "within_0p01_pp",
    ]
    _write_csv(os.path.join(root, "results", "reproduction", "comparison.csv"),
               comp_rows, comp_fields)

    # Checks
    checks_ref = ref["reproduction_checks"]
    def find_row(layer, expert, proj, mid):
        for r in rows:
            if (int(r["layer"]) == layer and int(r["expert"]) == expert
                    and r["projection"] == proj and r["method_id"] == mid):
                return r
        return None

    reg_row = find_row(
        checks_ref["regression_layer"], checks_ref["regression_expert"],
        checks_ref["regression_projection"], checks_ref["regression_method"],
    )
    reg_val = _f(reg_row["relative_l2_percent"]) if reg_row else None
    block_sum = int(sum(int(r["selected_large_scale_blocks"])
                        for r in by_method["05"] if str(r.get("selected_large_scale_blocks", "")) != ""))
    # INT4 vs E2M1 on G32 E4M3 five
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(int(r["layer"]), int(r["expert"]), r["projection"])][r["method_id"]] = _f(r["relative_l2_percent"])
    deltas = []
    for key, d in by_key.items():
        if "07" in d and "09" in d:
            deltas.append((key, d["09"] - d["07"]))
    int4_wins = sum(1 for _, dl in deltas if dl < 0)
    e2m1_wins = sum(1 for _, dl in deltas if dl > 0)
    ties = sum(1 for _, dl in deltas if dl == 0)
    worst_07 = max([r for r in by_method["07"]], key=lambda r: _f(r["relative_l2_percent"]))
    worst_09 = max([r for r in by_method["09"]], key=lambda r: _f(r["relative_l2_percent"]))
    worst_05 = max([r for r in by_method["05"]], key=lambda r: _f(r["relative_l2_percent"]))

    checks = {
        "regression_target": checks_ref["regression_relative_l2_percent"],
        "regression_reproduced": reg_val,
        "regression_abs_diff": abs(reg_val - checks_ref["regression_relative_l2_percent"]) if reg_val is not None else None,
        "regression_pass": (reg_val is not None and abs(reg_val - checks_ref["regression_relative_l2_percent"]) <= 1e-4),
        "mxfp4_dual_selected_large_blocks_sum": block_sum,
        "mxfp4_dual_selected_large_blocks_reference": checks_ref["mxfp4_dual_large_exponent_blocks"],
        "mxfp4_dual_large_blocks_match": block_sum == checks_ref["mxfp4_dual_large_exponent_blocks"],
        "int4_vs_e2m1_g32_e4m3_five": {
            "int4_wins": int4_wins, "e2m1_wins": e2m1_wins, "ties": ties,
            "total": len(deltas),
            "int4_wins_reference": checks_ref["g32_e4m3_five_int4_wins_out_of_36"],
            "match": int4_wins == checks_ref["g32_e4m3_five_int4_wins_out_of_36"],
        },
        "worst_matrix_method07": {
            "layer": int(worst_07["layer"]), "expert": int(worst_07["expert"]),
            "projection": worst_07["projection"],
            "error": _f(worst_07["relative_l2_percent"]),
        },
        "worst_matrix_method09": {
            "layer": int(worst_09["layer"]), "expert": int(worst_09["expert"]),
            "projection": worst_09["projection"],
            "error": _f(worst_09["relative_l2_percent"]),
        },
        "worst_matrix_method05": {
            "layer": int(worst_05["layer"]), "expert": int(worst_05["expert"]),
            "projection": worst_05["projection"],
            "error": _f(worst_05["relative_l2_percent"]),
        },
        "max_abs_diff_pp_all_methods": max(r["abs_diff_pp"] for r in comp_rows),
        "threshold_pp": checks_ref["preliminary_mean_diff_threshold_pp"],
        "methods_over_threshold": [r["method_id"] for r in comp_rows
                                   if r["abs_diff_pp"] >= checks_ref["preliminary_mean_diff_threshold_pp"]],
        "all_within_threshold": all(r["within_0p01_pp"] for r in comp_rows),
    }
    with open(os.path.join(root, "results", "reproduction", "reproduction_checks.json"), "w") as f:
        json.dump(_json_clean(checks), f, indent=2, ensure_ascii=False)
    print("[analyze] reproduction comparison:")
    for r in comp_rows:
        print(f"  {r['method']}: orig={r['original_mean']:.4f} repro={r['reproduced_mean']:.4f} "
              f"diff={r['abs_diff_pp']:.6f}pp worst={r['worst_error']:.4f} "
              f"@L{r['worst_layer']}/E{r['worst_expert']}/{r['worst_projection']}")
    print("[analyze] reproduction checks:", json.dumps(_json_clean(checks), ensure_ascii=False))
    return checks


# ---------------------------------------------------------------------------
# Extended (1B)
# ---------------------------------------------------------------------------
def analyze_extended(root: str) -> None:
    ext_dir = os.path.join(root, "results", "extended")
    rows = _read_csv(os.path.join(ext_dir, "extended_results.csv"))
    stat_rows = _read_csv(os.path.join(ext_dir, "weight_statistics.csv"))
    method_names = {}
    for r in rows:
        method_names[r["method_id"]] = r["quant_method"]

    # per-method overall stats
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method_id"]].append(r)
    overall_rows = []
    for mid in CORE_METHOD_IDS:
        mrows = by_method[mid]
        errs = [_f(r["relative_l2_percent"]) for r in mrows]
        st = _stats(errs)
        worst = max(mrows, key=lambda r: _f(r["relative_l2_percent"]))
        overall_rows.append({
            "method_id": mid, "quant_method": method_names[mid],
            **{k: st[k] for k in ["count", "mean", "median", "std", "min", "p90", "p95", "p99", "max"]},
            "worst_layer": int(worst["layer"]), "worst_expert": int(worst["expert"]),
            "worst_projection": worst["projection"],
        })
    _write_csv(os.path.join(ext_dir, "summary_stats.csv"), overall_rows,
               ["method_id", "quant_method", "count", "mean", "median", "std", "min",
                "p90", "p95", "p99", "max", "worst_layer", "worst_expert", "worst_projection"])

    # layer summary
    layer_rows = []
    for mid in CORE_METHOD_IDS:
        for layer in range(40):
            sub = [r for r in by_method[mid] if int(r["layer"]) == layer]
            if not sub:
                continue
            st = _stats([_f(r["relative_l2_percent"]) for r in sub])
            worst = max(sub, key=lambda r: _f(r["relative_l2_percent"]))
            layer_rows.append({
                "layer": layer, "method_id": mid, "quant_method": method_names[mid],
                **st,
                "worst_expert": int(worst["expert"]), "worst_projection": worst["projection"],
                "worst_error": _f(worst["relative_l2_percent"]),
            })
    _write_csv(os.path.join(ext_dir, "layer_summary.csv"), layer_rows,
               ["layer", "method_id", "quant_method", "count", "mean", "median", "std",
                "min", "p90", "p95", "p99", "max", "worst_expert", "worst_projection", "worst_error"])

    # projection summary
    proj_rows = []
    for mid in CORE_METHOD_IDS:
        for proj in PROJ_ORDER:
            sub = [r for r in by_method[mid] if r["projection"] == proj]
            if not sub:
                continue
            st = _stats([_f(r["relative_l2_percent"]) for r in sub])
            worst = max(sub, key=lambda r: _f(r["relative_l2_percent"]))
            proj_rows.append({
                "projection": proj, "method_id": mid, "quant_method": method_names[mid],
                **st,
                "worst_layer": int(worst["layer"]), "worst_expert": int(worst["expert"]),
                "worst_error": _f(worst["relative_l2_percent"]),
            })
    _write_csv(os.path.join(ext_dir, "projection_summary.csv"), proj_rows,
               ["projection", "method_id", "quant_method", "count", "mean", "median", "std",
                "min", "p90", "p95", "p99", "max", "worst_layer", "worst_expert", "worst_error"])

    # expert summary
    exp_rows = []
    for mid in CORE_METHOD_IDS:
        for expert in EXT_EXPERTS:
            sub = [r for r in by_method[mid] if int(r["expert"]) == expert]
            if not sub:
                continue
            st = _stats([_f(r["relative_l2_percent"]) for r in sub])
            worst = max(sub, key=lambda r: _f(r["relative_l2_percent"]))
            exp_rows.append({
                "expert": expert, "method_id": mid, "quant_method": method_names[mid],
                **st,
                "worst_layer": int(worst["layer"]), "worst_projection": worst["projection"],
                "worst_error": _f(worst["relative_l2_percent"]),
            })
    _write_csv(os.path.join(ext_dir, "expert_summary.csv"), exp_rows,
               ["expert", "method_id", "quant_method", "count", "mean", "median", "std",
                "min", "p90", "p95", "p99", "max", "worst_layer", "worst_projection", "worst_error"])

    # worst 10 per method
    worst10_rows = []
    for mid in CORE_METHOD_IDS:
        ordered = sorted(by_method[mid], key=lambda r: _f(r["relative_l2_percent"]), reverse=True)[:10]
        for rank, r in enumerate(ordered, 1):
            worst10_rows.append({
                "method_id": mid, "rank": rank, "layer": int(r["layer"]),
                "expert": int(r["expert"]), "projection": r["projection"],
                "relative_l2_percent": _f(r["relative_l2_percent"]),
            })
    _write_csv(os.path.join(ext_dir, "worst10.csv"), worst10_rows,
               ["method_id", "rank", "layer", "expert", "projection", "relative_l2_percent"])

    # pivot errors for int4 (09) vs e2m1 (07)
    err = defaultdict(dict)
    shape_map = {}
    for r in rows:
        key = (int(r["layer"]), int(r["expert"]), r["projection"])
        err[key][r["method_id"]] = _f(r["relative_l2_percent"])
        shape_map[key] = r.get("shape", "")

    stat_by_key = {(int(r["layer"]), int(r["expert"]), r["projection"]): r for r in stat_rows}
    oracle_rows = []
    delta_rows = []
    for key in sorted(err.keys()):
        d = err[key]
        if "07" not in d or "09" not in d:
            continue
        e2 = d["07"]
        i4 = d["09"]
        delta = i4 - e2  # >0 => E2M1 better, <0 => INT4 better
        if delta > 0:
            winner = "e2m1"
            selected = e2
            sel_method = method_names["07"]
        elif delta < 0:
            winner = "int4"
            selected = i4
            sel_method = method_names["09"]
        else:
            winner = "tie"
            selected = e2
            sel_method = method_names["07"]
        layer, expert, projection = key
        oracle_rows.append({
            "layer": layer, "expert": expert, "projection": projection,
            "shape": shape_map.get(key, ""),
            "error_signed_int4_g32_e4m3_five": i4,
            "error_e2m1_g32_e4m3_five": e2,
            "delta_error": delta,
            "winner": winner,
            "selected_format": {"e2m1": "E2M1_G32_E4M3_Five",
                                "int4": "Signed_INT4_G32_E4M3_Five",
                                "tie": "tie"}[winner],
            "selected_method": sel_method,
            "selected_error": selected,
            "improvement_vs_int4_pp": i4 - selected,
            "improvement_vs_e2m1_pp": e2 - selected,
        })
        drows = {
            "layer": layer, "expert": expert, "projection": projection,
            "error_int4_g32_e4m3_five": i4,
            "error_e2m1_g32_e4m3_five": e2,
            "delta_error": delta,
            "winner": winner,
        }
        strow = stat_by_key.get(key)
        if strow:
            for feat in FEATURE_COLUMNS:
                if feat in strow and strow[feat] != "":
                    drows[feat] = _f(strow[feat])
        delta_rows.append(drows)

    oracle_fields = [
        "layer", "expert", "projection", "shape",
        "error_signed_int4_g32_e4m3_five", "error_e2m1_g32_e4m3_five",
        "delta_error", "winner", "selected_format", "selected_method",
        "selected_error", "improvement_vs_int4_pp", "improvement_vs_e2m1_pp",
    ]
    _write_csv(os.path.join(ext_dir, "mixed_format_oracle.csv"), oracle_rows, oracle_fields)
    _write_csv(os.path.join(ext_dir, "delta_error.csv"), delta_rows,
               ["layer", "expert", "projection", "error_int4_g32_e4m3_five",
                "error_e2m1_g32_e4m3_five", "delta_error", "winner"] + FEATURE_COLUMNS)

    # mixed format summary by scope
    mf_summary_rows = []
    scopes = ["all"] + PROJ_ORDER
    for scope in scopes:
        if scope == "all":
            sub = oracle_rows
        else:
            sub = [r for r in oracle_rows if r["projection"] == scope]
        n = len(sub)
        if n == 0:
            continue
        i4 = np.array([r["error_signed_int4_g32_e4m3_five"] for r in sub])
        e2 = np.array([r["error_e2m1_g32_e4m3_five"] for r in sub])
        best = np.minimum(i4, e2)
        w_int4 = sum(1 for r in sub if r["winner"] == "int4")
        w_e2m1 = sum(1 for r in sub if r["winner"] == "e2m1")
        w_tie = sum(1 for r in sub if r["winner"] == "tie")
        for label, arr in [("all_int4", i4), ("all_e2m1", e2), ("oracle", best)]:
            mf_summary_rows.append({
                "scope": scope, "method": label, "count": n,
                "mean_error": float(arr.mean()), "median_error": float(np.median(arr)),
                "p95_error": float(np.percentile(arr, 95)), "max_error": float(arr.max()),
                "mean_improvement_vs_all_int4_pp": float(i4.mean() - arr.mean()),
                "max_error_reduction_vs_all_int4_pp": float(i4.max() - arr.max()),
                "mean_improvement_vs_all_e2m1_pp": float(e2.mean() - arr.mean()),
                "max_error_reduction_vs_all_e2m1_pp": float(e2.max() - arr.max()),
                "selected_int4_ratio": w_int4 / n if label == "oracle" else "",
                "selected_e2m1_ratio": w_e2m1 / n if label == "oracle" else "",
                "tie_ratio": w_tie / n if label == "oracle" else "",
            })
    _write_csv(os.path.join(ext_dir, "mixed_format_summary.csv"), mf_summary_rows,
               ["scope", "method", "count", "mean_error", "median_error", "p95_error",
                "max_error", "mean_improvement_vs_all_int4_pp",
                "max_error_reduction_vs_all_int4_pp", "mean_improvement_vs_all_e2m1_pp",
                "max_error_reduction_vs_all_e2m1_pp", "selected_int4_ratio",
                "selected_e2m1_ratio", "tie_ratio"])

    # correlation: weight features vs delta/error targets, overall and per projection
    corr_rows = []
    target_cols = {
        "delta_error": "delta_error",
        "error_e2m1_g32_e4m3_five": "error_e2m1_g32_e4m3_five",
        "error_int4_g32_e4m3_five": "error_int4_g32_e4m3_five",
    }
    for scope in scopes:
        sub = delta_rows if scope == "all" else [r for r in delta_rows if r["projection"] == scope]
        for target, tcol in target_cols.items():
            y = np.array([r[tcol] for r in sub if tcol in r], dtype=np.float64)
            if y.size == 0:
                continue
            sub_t = [r for r in sub if tcol in r]
            for feat in FEATURE_COLUMNS:
                xs = [r[feat] for r in sub_t if feat in r]
                if len(xs) != len(sub_t):
                    continue
                x = np.array(xs, dtype=np.float64)
                corr_rows.append({
                    "scope": scope, "target": target, "feature": feat, "n": len(x),
                    "pearson_r": _pearson(x, y),
                    "spearman_rho": _spearman(x, y),
                })
    _write_csv(os.path.join(ext_dir, "correlation.csv"), corr_rows,
               ["scope", "target", "feature", "n", "pearson_r", "spearman_rho"])

    # concise console summary
    print("[analyze] extended overall summary:")
    for r in overall_rows:
        print(f"  {r['method_id']} {r['quant_method']}: mean={r['mean']:.4f} worst={r['max']:.4f}")
    all_mf = {r["method"]: r for r in mf_summary_rows if r["scope"] == "all"}
    print("[analyze] mixed format oracle (all):",
          {k: (round(v["mean_error"], 4), round(v["max_error"], 4)) for k, v in all_mf.items()})
    print("[analyze] oracle selection ratio: int4=", round(all_mf["oracle"]["selected_int4_ratio"], 4),
          "e2m1=", round(all_mf["oracle"]["selected_e2m1_ratio"], 4),
          "tie=", round(all_mf["oracle"]["tie_ratio"], 4))


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
def analyze_ablation(root: str) -> None:
    abl_dir = os.path.join(root, "results", "ablation")
    rows = _read_csv(os.path.join(abl_dir, "group_size_ablation.csv"))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["element_format"], int(r["group_size"]))].append(r)
    out = []
    for fmt in ["e2m1", "int4_signed"]:
        for G in [16, 32, 64, 128]:
            sub = groups[(fmt, G)]
            if not sub:
                continue
            errs = [_f(r["relative_l2_percent"]) for r in sub]
            st = _stats(errs)
            worst = max(sub, key=lambda r: _f(r["relative_l2_percent"]))
            r0 = sub[0]
            out.append({
                "element_format": fmt, "group_size": G, "quant_method": r0["quant_method"],
                "count": st["count"], "mean_relative_l2_percent": st["mean"],
                "median_relative_l2_percent": st["median"],
                "std_relative_l2_percent": st["std"],
                "p90_relative_l2_percent": st["p90"],
                "p95_relative_l2_percent": st["p95"],
                "p99_relative_l2_percent": st["p99"],
                "worst_relative_l2_percent": st["max"],
                "worst_layer": int(worst["layer"]), "worst_expert": int(worst["expert"]),
                "worst_projection": worst["projection"],
                "mean_mse": float(np.mean([_f(r["mse"]) for r in sub])),
                "mean_mae": float(np.mean([_f(r["mae"]) for r in sub])),
                "max_abs_error": max(_f(r["max_abs_error"]) for r in sub),
                "theoretical_bits_per_weight": _f(r0["theoretical_bits_per_weight"]),
                "theoretical_storage_bytes_per_matrix": _f(r0["theoretical_storage_bytes"]),
                "data_storage_gib_all_weights": _f(r0["data_storage_gib_all_weights"]),
                "scale_storage_gib_all_weights": _f(r0["scale_storage_gib_all_weights"]),
                "matrix_scale_storage_gib_all_weights": _f(r0["matrix_scale_storage_gib_all_weights"]),
                "scale_storage_overhead_gib": _f(r0["scale_storage_overhead_gib"]),
                "total_storage_gib_all_weights": _f(r0["total_storage_gib_all_weights"]),
                "scale_storage_overhead_percent": _f(r0["scale_storage_overhead_percent"]),
            })
    _write_csv(os.path.join(abl_dir, "ablation_summary.csv"), out,
               ["element_format", "group_size", "quant_method", "count",
                "mean_relative_l2_percent", "median_relative_l2_percent",
                "std_relative_l2_percent", "p90_relative_l2_percent",
                "p95_relative_l2_percent", "p99_relative_l2_percent",
                "worst_relative_l2_percent", "worst_layer", "worst_expert",
                "worst_projection", "mean_mse", "mean_mae", "max_abs_error",
                "theoretical_bits_per_weight", "theoretical_storage_bytes_per_matrix",
                "data_storage_gib_all_weights", "scale_storage_gib_all_weights",
                "matrix_scale_storage_gib_all_weights", "scale_storage_overhead_gib",
                "total_storage_gib_all_weights", "scale_storage_overhead_percent"])
    print("[analyze] ablation summary:")
    for r in out:
        print(f"  {r['element_format']:12s} G{r['group_size']:<3d} mean={r['mean_relative_l2_percent']:.4f} "
              f"worst={r['worst_relative_l2_percent']:.4f} bpw={r['theoretical_bits_per_weight']:.6f} "
              f"total_GiB={r['total_storage_gib_all_weights']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["reproduction", "extended", "ablation", "all"])
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    args = ap.parse_args()
    if args.stage in ("reproduction", "all"):
        analyze_reproduction(args.out_root)
    if args.stage in ("extended", "all"):
        analyze_extended(args.out_root)
    if args.stage in ("ablation", "all"):
        analyze_ablation(args.out_root)


if __name__ == "__main__":
    main()
