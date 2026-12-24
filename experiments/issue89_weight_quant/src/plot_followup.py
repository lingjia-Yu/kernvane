"""Follow-up figures for robustness, near-tie classification, G16 INT4, and within-layer experts."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"
METHOD_LABELS = {
    "01": "01 INT8 row FP32",
    "05": "05 MXFP4 G32 E8M0 dual",
    "07": "07 E2M1 G32 E4M3 five",
    "09": "09 INT4 G32 E4M3 five",
    "11": "11 E2M1 G16 E4M3 five",
    "12": "12 INT4 G16 E4M3 five",
}
METHOD_ORDER = ["01", "05", "07", "09", "11", "12"]
METHOD_COLORS = {
    "01": "#4e79a7", "05": "#f28e2b", "07": "#59a14f",
    "09": "#e15759", "11": "#b07aa1", "12": "#17becf",
}
PROJ_COLORS = {"gate": "#4e79a7", "up": "#f28e2b", "down": "#59a14f"}
GROUP_SIZES = [16, 32, 64, 128]


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.unicode_minus": False,
    })


def _save(fig, fig_dir, name, dpi=180):
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name + ".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def _f(v):
    return float(v)


def fig11_robustness(root, fig_dir):
    rob_dir = os.path.join(root, "results", "robustness")
    corr = _read(os.path.join(rob_dir, "correlation_robustness.csv"))
    rand = _read(os.path.join(rob_dir, "random_experts_correlation.csv"))
    gs = _read(os.path.join(rob_dir, "group_size_correlation.csv"))
    gs_sum = _read(os.path.join(rob_dir, "group_size_delta_summary.csv"))
    feat = "block_absmax_over_block_mean_abs_mean"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    # Panel A leave-out subsets + random experts
    subsets = ["all", "drop_L25_E0", "drop_L39", "drop_top1pct_abs_delta", "drop_top1pct_positive_delta"]
    labels = ["all", "drop L25/E0", "drop L39", "drop top1% |delta|", "drop top1% +delta"]
    pear, spear = [], []
    for s in subsets:
        row = [r for r in corr if r["subset"] == s and r["feature"] == feat][0]
        pear.append(_f(row["pearson_r"])); spear.append(_f(row["spearman_rho"]))
    rrow = [r for r in rand if r["scope"] == "all" and r["feature"] == feat][0]
    labels.append("random 8 experts")
    pear.append(_f(rrow["pearson_r"])); spear.append(_f(rrow["spearman_rho"]))
    x = np.arange(len(labels)); w = 0.38
    axes[0].bar(x - w / 2, pear, w, color="#4e79a7", label="Pearson r")
    axes[0].bar(x + w / 2, spear, w, color="#f28e2b", label="Spearman rho")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0.94, 1.0)
    axes[0].set_title("Correlation robustness: drop subsets + random experts")
    axes[0].set_ylabel("Correlation with delta_error")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)

    # Panel B across group sizes
    gs_vals = []
    for G in GROUP_SIZES:
        row = [r for r in gs if int(r["group_size"]) == G and r["scope"] == "all" and r["feature"] == feat][0]
        gs_vals.append((_f(row["pearson_r"]), _f(row["spearman_rho"])))
    x = np.arange(len(GROUP_SIZES)); w = 0.38
    axes[1].bar(x - w / 2, [v[0] for v in gs_vals], w, color="#4e79a7", label="Pearson r")
    axes[1].bar(x + w / 2, [v[1] for v in gs_vals], w, color="#f28e2b", label="Spearman rho")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"G{G}" for G in GROUP_SIZES])
    axes[1].set_ylim(0.94, 1.0)
    axes[1].set_title(f"Correlation robustness: group size\nfeature = {feat}")
    axes[1].set_ylabel("Correlation with delta_error")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)

    # Panel C mean delta and INT4 win rate across G
    byg = {int(r["group_size"]): r for r in gs_sum}
    mean_delta = [_f(byg[G]["mean_delta"]) for G in GROUP_SIZES]
    win_rate = [_f(byg[G]["int4_win_rate"]) for G in GROUP_SIZES]
    axes[2].bar([f"G{G}" for G in GROUP_SIZES], mean_delta,
                color=["#59a14f" if v < 0 else "#e15759" for v in mean_delta])
    axes[2].axhline(0, color="#333333", linewidth=0.8)
    axes[2].set_ylabel("Mean delta_error = err_INT4 - err_E2M1 (pp)")
    axes[2].set_title("Format advantage flips with group size")
    ax2 = axes[2].twinx()
    ax2.plot(range(len(GROUP_SIZES)), win_rate, marker="o", color="#4e79a7", label="INT4 win rate")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("INT4 win rate")
    ax2.grid(False)
    for i, v in enumerate(win_rate):
        ax2.text(i, v + 0.04, f"{100*v:.1f}%", ha="center", fontsize=7.5, color="#4e79a7")
    fig.suptitle("Correlation robustness and group-size format preference (960 matrices)", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "fig11_robustness_correlation")


def fig12_within_layer(root, fig_dir):
    wl_dir = os.path.join(root, "results", "within_layer")
    summary = _read(os.path.join(wl_dir, "within_layer_summary.csv"))
    layer_var = _read(os.path.join(wl_dir, "within_layer_layer_variation.csv"))
    by_mid = {r["method_id"]: r for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    x = np.arange(len(METHOD_ORDER)); w = 0.38
    within_std = [_f(by_mid[m]["mean_within_layer_expert_std"]) for m in METHOD_ORDER]
    cross_std = [_f(by_mid[m]["mean_cross_layer_same_expert_std"]) for m in METHOD_ORDER]
    axes[0].bar(x - w / 2, within_std, w, color="#4e79a7", label="mean within-layer expert std")
    axes[0].bar(x + w / 2, cross_std, w, color="#f28e2b", label="mean cross-layer same-ID std")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Std of expert mean relative L2 (%)")
    axes[0].set_title("Within-layer (256 experts) vs cross-layer same-ID variation")
    axes[0].legend(frameon=False, fontsize=8)

    for mid in METHOD_ORDER:
        rows = sorted([r for r in layer_var if r["method_id"] == mid], key=lambda r: int(r["layer"]))
        layers = [int(r["layer"]) for r in rows]
        ranges = [_f(r["range"]) for r in rows]
        axes[1].plot(layers, ranges, marker="o", markersize=2.5, linewidth=1.4,
                     color=METHOD_COLORS[mid], label=METHOD_LABELS[mid])
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Within-layer expert error range (max-min, pp)")
    axes[1].set_title("Within-layer expert error range across 40 layers (256 experts each)")
    axes[1].set_xticks(range(0, 40, 4))
    axes[1].legend(frameon=True, framealpha=0.9, fontsize=7, ncol=2)
    fig.suptitle("Expert variability is measured inside each layer, not by averaging expert IDs across layers", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "fig12_within_layer_expert_variation")


def fig13_classification(root, fig_dir):
    rob_dir = os.path.join(root, "results", "robustness")
    metrics = _read(os.path.join(rob_dir, "classification_metrics.csv"))
    ext = _read(os.path.join(rob_dir, "external_expert_classification_metrics.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    # Panel A: internal grouped CV near-tie10/25 balanced accuracy for models
    subsets = ["all", "near_tie_25pct_abs_delta", "near_tie_10pct_abs_delta"]
    models = ["threshold_feature", "logistic_features"]
    width = 0.2
    x = np.arange(len(GROUP_SIZES))
    for si, sub in enumerate(subsets[1:]):
        for mi, model in enumerate(models):
            vals = []
            for G in GROUP_SIZES:
                row = [r for r in metrics if int(r["group_size"]) == G and r["model"] == model and r["subset"] == sub][0]
                vals.append(_f(row["balanced_accuracy"]))
            axes[0].bar(x + (si * len(models) + mi - 1.5) * width, vals, width,
                        label=f"{sub.replace('_abs_delta', '')} / {model.split('_')[0]}",
                        color=("#4e79a7" if model == "threshold_feature" else "#59a14f") if si == 0 else
                              ("#a6bddb" if model == "threshold_feature" else "#a1d99b"))
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"G{G}" for G in GROUP_SIZES])
    axes[0].set_ylim(0, 1.06)
    axes[0].axhline(0.5, color="#333333", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("Near-tie winner classification (within-set grouped CV)")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    # Panel B: external original->random experts, G32
    ext_rows = [r for r in ext if r["train_set"] == "original_8_experts"]
    subsets2 = ["all", "near_tie_25pct_abs_delta", "near_tie_10pct_abs_delta"]
    models2 = ["majority_int4", "threshold_feature", "logistic_features"]
    colors = {"majority_int4": "#c7c7c7", "threshold_feature": "#f28e2b", "logistic_features": "#59a14f"}
    x = np.arange(len(subsets2)); width = 0.25
    for mi, model in enumerate(models2):
        vals = []
        for sub in subsets2:
            row = [r for r in ext_rows if r["model"] == model and r["subset"] == sub][0]
            vals.append(_f(row["balanced_accuracy"]))
        axes[1].bar(x + (mi - 1) * width, vals, width, label=model, color=colors[model])
        for i, v in enumerate(vals):
            axes[1].text(x[i] + (mi - 1) * width, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["all", "near-tie 25%", "near-tie 10%"])
    axes[1].set_ylim(0, 1.1)
    axes[1].axhline(0.5, color="#333333", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Balanced accuracy")
    axes[1].set_title("External check: train on original 8 experts,\ntest on disjoint random 8 experts (G32)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("High correlation is not automatically a reliable format selector", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "fig13_near_tie_classification")


def fig14_group_size_960(root, fig_dir):
    rob_dir = os.path.join(root, "results", "robustness")
    rows = _read(os.path.join(rob_dir, "group_size_delta_summary.csv"))
    byg = {int(r["group_size"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    Gs = GROUP_SIZES
    e2 = [_f(byg[G]["mean_e2m1"]) for G in Gs]
    i4 = [_f(byg[G]["mean_int4"]) for G in Gs]
    axes[0].plot(Gs, e2, marker="o", color="#59a14f", label="E2M1 G E4M3 five")
    axes[0].plot(Gs, i4, marker="s", color="#e15759", label="Signed INT4 G E4M3 five")
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(Gs); axes[0].set_xticklabels([str(G) for G in Gs])
    axes[0].set_xlabel("Group size"); axes[0].set_ylabel("Mean relative L2 error (%)")
    axes[0].set_title("Mean error vs group size (960 matrices)")
    axes[0].legend(frameon=False, fontsize=8)

    max_e2 = [_f(byg[G]["max_e2m1_error"]) for G in Gs]
    max_i4 = [_f(byg[G]["max_int4_error"]) for G in Gs]
    axes[1].plot(Gs, max_e2, marker="o", color="#59a14f", label="E2M1 worst")
    axes[1].plot(Gs, max_i4, marker="s", color="#e15759", label="INT4 worst")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(Gs); axes[1].set_xticklabels([str(G) for G in Gs])
    axes[1].set_xlabel("Group size"); axes[1].set_ylabel("Worst relative L2 error (%)")
    axes[1].set_title("Worst-case error vs group size")
    axes[1].legend(frameon=False, fontsize=8)

    delta = [_f(byg[G]["mean_delta"]) for G in Gs]
    axes[2].bar([str(G) for G in Gs], delta,
                color=["#59a14f" if v < 0 else "#e15759" for v in delta])
    axes[2].axhline(0, color="#333333", linewidth=0.8)
    axes[2].set_xlabel("Group size"); axes[2].set_ylabel("Mean delta = INT4 - E2M1 (pp)")
    axes[2].set_title("Mean format advantage (negative = INT4 better)")
    for i, v in enumerate(delta):
        axes[2].text(i, v + (0.03 if v >= 0 else -0.08), f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("Group-size sweep on the original 960 matrices: INT4 vs E2M1", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "fig14_group_size_960_delta")


def fig15_g16_scatter(root, fig_dir):
    rows = _read(os.path.join(root, "results", "robustness", "group_size_delta.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    for proj in ["gate", "up", "down"]:
        sub = [r for r in rows if r["projection"] == proj]
        ax.scatter([_f(r["e2m1_g16"]) for r in sub], [_f(r["int4_g16"]) for r in sub],
                   s=12, alpha=0.65, color=PROJ_COLORS[proj], label=proj)
    lo = min(min(_f(r["e2m1_g16"]), _f(r["int4_g16"])) for r in rows)
    hi = max(max(_f(r["e2m1_g16"]), _f(r["int4_g16"])) for r in rows)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="y = x")
    n_i = sum(1 for r in rows if _f(r["delta_g16"]) < 0)
    ax.set_xlabel("E2M1 G16 E4M3 five: relative L2 error (%)")
    ax.set_ylabel("Signed INT4 G16 E4M3 five: relative L2 error (%)")
    ax.set_title("Per-matrix error at G16: Signed INT4 vs E2M1 (960 matrices)")
    ax.text(0.03, 0.97, f"INT4 better: {n_i}/{len(rows)} ({100*n_i/len(rows):.1f}%)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9})
    ax.legend(frameon=True, framealpha=0.9)
    ax.set_aspect("equal", adjustable="box")
    _save(fig, fig_dir, "fig15_g16_int4_vs_e2m1_scatter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    args = ap.parse_args()
    _style()
    root = args.out_root
    fig_dir = os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig11_robustness(root, fig_dir)
    fig12_within_layer(root, fig_dir)
    fig13_classification(root, fig_dir)
    fig14_group_size_960(root, fig_dir)
    fig15_g16_scatter(root, fig_dir)
    print("follow-up figures written to", fig_dir)


if __name__ == "__main__":
    main()
