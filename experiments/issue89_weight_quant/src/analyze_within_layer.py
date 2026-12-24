"""Analyze within-layer all-256-expert experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"
METHOD_IDS = ["01", "05", "07", "09", "11", "12"]
PROJ_ORDER = ["gate", "up", "down"]


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    args = ap.parse_args()
    root = args.out_root
    out_dir = os.path.join(root, "results", "within_layer")
    rows = _read_csv(os.path.join(out_dir, "within_layer_expert_errors.csv"))
    # map (method, layer, expert) -> expert_mean
    data = defaultdict(dict)  # method -> layer -> expert -> err
    method_names = {}
    for r in rows:
        mid = r["method_id"]
        method_names[mid] = r["quant_method"]
        data[mid].setdefault(int(r["layer"]), {})[int(r["expert"])] = float(r["expert_mean_relative_l2_percent"])

    layer_rows = []
    summary_rows = []
    for mid in METHOD_IDS:
        if mid not in data:
            continue
        layers = sorted(data[mid])
        layer_means = []
        within_stds = []
        within_ranges = []
        for layer in layers:
            d = data[mid][layer]
            exps = sorted(d)
            vals = np.array([d[e] for e in exps], dtype=np.float64)
            layer_means.append(float(vals.mean()))
            within_stds.append(float(vals.std(ddof=0)))
            within_ranges.append(float(vals.max() - vals.min()))
            layer_rows.append({
                "method_id": mid, "quant_method": method_names[mid], "layer": layer,
                "n_experts": len(vals),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "range": float(vals.max() - vals.min()),
                "p50": float(np.percentile(vals, 50)),
                "p90": float(np.percentile(vals, 90)),
                "p95": float(np.percentile(vals, 95)),
                "p99": float(np.percentile(vals, 99)),
                "min_expert": int(exps[int(np.argmin(vals))]),
                "max_expert": int(exps[int(np.argmax(vals))]),
            })
        # cross-layer variation for same expert ID
        experts_all = sorted({e for layer in layers for e in data[mid][layer]})
        cross_stds, cross_ranges = [], []
        for e in experts_all:
            vals = np.array([data[mid][l][e] for l in layers if e in data[mid][l]], dtype=np.float64)
            if vals.size < 2:
                continue
            cross_stds.append(float(vals.std(ddof=0)))
            cross_ranges.append(float(vals.max() - vals.min()))
        mean_within_std = float(np.mean(within_stds))
        mean_within_range = float(np.mean(within_ranges))
        max_idx = int(np.argmax(within_stds))
        min_idx = int(np.argmin(within_stds))
        max_range_idx = int(np.argmax(within_ranges))
        summary_rows.append({
            "method_id": mid, "quant_method": method_names[mid],
            "n_layers": len(layers), "n_experts_per_layer": 256,
            "mean_within_layer_expert_std": mean_within_std,
            "median_within_layer_expert_std": float(np.median(within_stds)),
            "min_within_layer_expert_std": float(np.min(within_stds)),
            "max_within_layer_expert_std": float(np.max(within_stds)),
            "worst_std_layer": layers[max_idx],
            "min_std_layer": layers[min_idx],
            "mean_within_layer_expert_range": mean_within_range,
            "median_within_layer_expert_range": float(np.median(within_ranges)),
            "min_within_layer_expert_range": float(np.min(within_ranges)),
            "max_within_layer_expert_range": float(np.max(within_ranges)),
            "max_range_layer": layers[max_range_idx],
            "mean_within_layer_p90_minus_p50": float(np.mean([
                r["p90"] - r["p50"] for r in layer_rows if r["method_id"] == mid
            ])),
            "mean_within_layer_p95_minus_p50": float(np.mean([
                r["p95"] - r["p50"] for r in layer_rows if r["method_id"] == mid
            ])),
            "between_layer_std_of_layer_means": float(np.std(layer_means, ddof=0)),
            "between_layer_mean_layer_range": float(max(layer_means) - min(layer_means)),
            "mean_cross_layer_same_expert_std": float(np.mean(cross_stds)) if cross_stds else 0.0,
            "mean_cross_layer_same_expert_range": float(np.mean(cross_ranges)) if cross_ranges else 0.0,
            "ratio_within_std_to_between_std": mean_within_std / float(np.std(layer_means, ddof=0)) if np.std(layer_means) > 0 else 0.0,
        })
    _write_csv(os.path.join(out_dir, "within_layer_layer_variation.csv"), layer_rows,
               ["method_id", "quant_method", "layer", "n_experts", "mean", "std", "min", "max",
                "range", "p50", "p90", "p95", "p99", "min_expert", "max_expert"])
    _write_csv(os.path.join(out_dir, "within_layer_summary.csv"), summary_rows,
               ["method_id", "quant_method", "n_layers", "n_experts_per_layer",
                "mean_within_layer_expert_std", "median_within_layer_expert_std",
                "min_within_layer_expert_std", "max_within_layer_expert_std", "worst_std_layer",
                "min_std_layer", "mean_within_layer_expert_range",
                "median_within_layer_expert_range", "min_within_layer_expert_range",
                "max_within_layer_expert_range", "max_range_layer",
                "mean_within_layer_p90_minus_p50", "mean_within_layer_p95_minus_p50",
                "between_layer_std_of_layer_means", "between_layer_mean_layer_range",
                "mean_cross_layer_same_expert_std", "mean_cross_layer_same_expert_range",
                "ratio_within_std_to_between_std"])
    with open(os.path.join(out_dir, "within_layer_summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)
    print("[within_analysis] summary:")
    for r in summary_rows:
        print(f"  {r['method_id']} {r['quant_method']}: "
              f"mean_within_std={r['mean_within_layer_expert_std']:.4f} "
              f"median_within_std={r['median_within_layer_expert_std']:.4f} "
              f"max_within_range={r['max_within_layer_expert_range']:.4f} "
              f"(layer {r['max_range_layer']}) "
              f"between_layer_std={r['between_layer_std_of_layer_means']:.4f} "
              f"mean_cross_layer_std={r['mean_cross_layer_same_expert_std']:.4f}")


if __name__ == "__main__":
    main()
