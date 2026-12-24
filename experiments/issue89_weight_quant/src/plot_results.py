"""Generate figures for Issue #89 (PNG and SVG, English labels)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"

METHOD_ORDER = ["01", "05", "07", "09", "11", "12"]
METHOD_LABELS = {
    "01": "01 INT8 row FP32",
    "05": "05 MXFP4 G32 E8M0 dual",
    "07": "07 E2M1 G32 E4M3 five",
    "09": "09 INT4 G32 E4M3 five",
    "11": "11 E2M1 G16 E4M3 five",
    "12": "12 INT4 G16 E4M3 five",
}
METHOD_COLORS = {
    "01": "#4e79a7",
    "05": "#f28e2b",
    "07": "#59a14f",
    "09": "#e15759",
    "11": "#b07aa1",
    "12": "#17becf",
}
PROJ_COLORS = {"gate": "#4e79a7", "up": "#f28e2b", "down": "#59a14f"}
EXT_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]
PROJ_ORDER = ["gate", "up", "down"]


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.unicode_minus": False,
    })


def _save(fig, fig_dir, name, dpi=180):
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name + ".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def _f(v):
    return float(v)


def plot_reproduction(root, fig_dir):
    rows = _read_csv(os.path.join(root, "results", "reproduction", "comparison.csv"))
    labels = [r["method_id"] for r in rows]
    orig = [float(r["original_mean"]) for r in rows]
    repro = [float(r["reproduced_mean"]) for r in rows]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x - w / 2, orig, w, label="Issue #89 reported mean", color="#c7c7c7", edgecolor="#555555")
    ax.bar(x + w / 2, repro, w, label="This reproduction mean", color="#4e79a7", edgecolor="#2d4f6b")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['method_id']}\n{r['method'].split('_', 1)[1]}" for r in rows],
                       rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean relative L2 error (%)")
    ax.set_title("Issue #89 reproduction: reported vs. reproduced mean relative L2 error (36 matrices)")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, fig_dir, "fig01_reproduction_comparison")


def _load_ext(root):
    rows = _read_csv(os.path.join(root, "results", "extended", "extended_results.csv"))
    by = defaultdict(list)
    for r in rows:
        by[r["method_id"]].append(r)
    return rows, by


def plot_core_layer(root, fig_dir, by):
    layers = sorted({int(r["layer"]) for r in by["01"]})
    fig, ax = plt.subplots(figsize=(10, 5))
    for mid in METHOD_ORDER:
        per_layer = []
        for l in layers:
            vals = [float(r["relative_l2_percent"]) for r in by[mid] if int(r["layer"]) == l]
            per_layer.append(np.mean(vals))
        ax.plot(layers, per_layer, marker="o", markersize=3, linewidth=1.6,
                color=METHOD_COLORS[mid], label=METHOD_LABELS[mid])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean relative L2 error (%)")
    ax.set_title("Layer-wise reconstruction error for the six core quantization methods")
    ax.set_xticks(layers[::4])
    ax.legend(frameon=True, framealpha=0.9, ncol=2)
    _save(fig, fig_dir, "fig02_core_layer_error")


def plot_projection_layer(root, fig_dir, by):
    layers = sorted({int(r["layer"]) for r in by["01"]})
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, sharey=True)
    for ax, proj in zip(axes, PROJ_ORDER):
        for mid in METHOD_ORDER:
            per_layer = []
            for l in layers:
                vals = [float(r["relative_l2_percent"]) for r in by[mid]
                        if int(r["layer"]) == l and r["projection"] == proj]
                per_layer.append(np.mean(vals))
            ax.plot(layers, per_layer, marker="o", markersize=2.8, linewidth=1.5,
                    color=METHOD_COLORS[mid], label=METHOD_LABELS[mid])
        ax.set_ylabel("Mean rel. L2 (%)")
        ax.set_title(f"{proj.capitalize()} projection layer-wise error (mean over 8 experts; n=8 per layer)")
        ax.set_xticks(layers[::4])
    axes[-1].set_xlabel("Layer")
    axes[0].legend(frameon=True, framealpha=0.9, ncol=3)
    fig.suptitle("Layer-wise error by projection", y=1.005)
    _save(fig, fig_dir, "fig03_projection_layer_error")


def plot_projection_boxplot(root, fig_dir, by):
    fig, axes = plt.subplots(1, len(METHOD_ORDER), figsize=(19, 4.5), sharey=True)
    for ax, mid in zip(axes, METHOD_ORDER):
        data = []
        for proj in PROJ_ORDER:
            vals = [float(r["relative_l2_percent"]) for r in by[mid] if r["projection"] == proj]
            data.append(vals)
        bp = ax.boxplot(data, tick_labels=[p.capitalize() for p in PROJ_ORDER],
                        patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "alpha": 0.4},
                        medianprops={"color": "#222222", "linewidth": 1.2})
        for patch, proj in zip(bp["boxes"], PROJ_ORDER):
            patch.set_facecolor(PROJ_COLORS[proj])
            patch.set_alpha(0.65)
        ax.set_title(METHOD_LABELS[mid])
        ax.set_ylim(0.0, None)
        ax.tick_params(axis="x", labelsize=8)
        ax.text(0.5, 0.98, "n=320 each", transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, color="#555555")
    axes[0].set_ylabel("Relative L2 error (%)")
    fig.suptitle("Error distribution by projection (960 matrices, fixed 8 experts, 40 layers)", y=1.02)
    fig.tight_layout()
    _save(fig, fig_dir, "fig04_projection_boxplot")


def plot_layer_expert_heatmap(root, fig_dir, by):
    layers = sorted({int(r["layer"]) for r in by["01"]})
    methods = ["07", "09", "11", "12"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 15))
    for ax, mid in zip(axes.reshape(-1), methods):
        mat = np.full((len(layers), len(EXT_EXPERTS)), np.nan)
        for i, l in enumerate(layers):
            for j, e in enumerate(EXT_EXPERTS):
                vals = [float(r["relative_l2_percent"]) for r in by[mid]
                        if int(r["layer"]) == l and int(r["expert"]) == e]
                if vals:
                    mat[i, j] = np.mean(vals)
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(EXT_EXPERTS)))
        ax.set_xticklabels([str(e) for e in EXT_EXPERTS], rotation=30)
        ax.set_yticks(range(0, len(layers), 4))
        ax.set_yticklabels([str(l) for l in layers[::4]])
        ax.set_xlabel("Expert ID (fixed sample)")
        ax.set_ylabel("Layer")
        ax.set_title(METHOD_LABELS[mid] + " (mean over 3 projections)")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label("Relative L2 error (%)", fontsize=8)
    fig.suptitle("Layer x Expert reconstruction error heatmaps (G32/G16 E4M3 five methods)", y=0.995)
    fig.tight_layout()
    _save(fig, fig_dir, "fig05_layer_expert_heatmap")


def plot_int4_vs_e2m1(root, fig_dir):
    rows = _read_csv(os.path.join(root, "results", "extended", "mixed_format_oracle.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    for proj in PROJ_ORDER:
        sub = [r for r in rows if r["projection"] == proj]
        ax.scatter([float(r["error_e2m1_g32_e4m3_five"]) for r in sub],
                   [float(r["error_signed_int4_g32_e4m3_five"]) for r in sub],
                   s=12, alpha=0.65, color=PROJ_COLORS[proj], label=proj)
    lo = min(min(float(r["error_e2m1_g32_e4m3_five"]), float(r["error_signed_int4_g32_e4m3_five"])) for r in rows)
    hi = max(max(float(r["error_e2m1_g32_e4m3_five"]), float(r["error_signed_int4_g32_e4m3_five"])) for r in rows)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="y = x")
    n_int4 = sum(1 for r in rows if r["winner"] == "int4")
    n_e2m1 = sum(1 for r in rows if r["winner"] == "e2m1")
    ax.set_xlabel("E2M1 G32 E4M3 five: relative L2 error (%)")
    ax.set_ylabel("Signed INT4 G32 E4M3 five: relative L2 error (%)")
    ax.set_title("Per-matrix error: Signed INT4 vs E2M1 (G32 E4M3 five)")
    ax.text(0.03, 0.97,
            f"INT4 better: {n_int4}/{len(rows)} ({100*n_int4/len(rows):.1f}%)\n"
            f"E2M1 better: {n_e2m1}/{len(rows)} ({100*n_e2m1/len(rows):.1f}%)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9})
    ax.legend(frameon=True, framealpha=0.9)
    ax.set_aspect("equal", adjustable="box")
    _save(fig, fig_dir, "fig06_int4_vs_e2m1_scatter")


def plot_feature_correlation(root, fig_dir):
    delta = _read_csv(os.path.join(root, "results", "extended", "delta_error.csv"))
    corr = _read_csv(os.path.join(root, "results", "extended", "correlation.csv"))
    corr_all = {(r["target"], r["feature"]): float(r["spearman_rho"])
                for r in corr if r["scope"] == "all" and r["pearson_r"] != ""}
    feats = ["std", "excess_kurtosis", "max_abs_over_rms", "abs_p99",
             "block_absmax_over_block_rms_mean", "block_absmax_over_block_mean_abs_p95"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    for ax, feat in zip(axes.reshape(-1), feats):
        for proj in PROJ_ORDER:
            sub = [r for r in delta if r["projection"] == proj]
            ax.scatter([float(r[feat]) for r in sub],
                       [float(r["delta_error"]) for r in sub],
                       s=10, alpha=0.55, color=PROJ_COLORS[proj], label=proj)
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        rho = corr_all.get(("delta_error", feat), float("nan"))
        pr = [float(r["pearson_r"]) for r in corr if r["scope"] == "all"
              and r["target"] == "delta_error" and r["feature"] == feat]
        pr = pr[0] if pr else float("nan")
        ax.set_title(f"{feat}\nPearson r={pr:.3f}, Spearman rho={rho:.3f}")
        ax.set_xlabel(feat)
        ax.set_ylabel("delta_error = err_INT4 - err_E2M1 (pp)")
    axes[0, 0].legend(frameon=True, framealpha=0.9, fontsize=8)
    fig.suptitle("Weight distribution features vs. INT4-minus-E2M1 error difference "
                 "(delta > 0 means E2M1 better)", y=1.01)
    fig.tight_layout()
    _save(fig, fig_dir, "fig07_weight_feature_correlation")

    # Correlation bar charts overall and per projection
    features = sorted({r["feature"] for r in corr if r["target"] == "delta_error"},
                      key=lambda f: abs(corr_all.get(("delta_error", f), 0.0)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    scopes = ["all", "gate", "up", "down"]
    for ax, scope in zip(axes.reshape(-1), scopes):
        sub = {r["feature"]: r for r in corr
               if r["scope"] == scope and r["target"] == "delta_error"}
        y = np.arange(len(features))
        pear = [float(sub[f]["pearson_r"]) if f in sub and sub[f]["pearson_r"] != "" else np.nan for f in features]
        spear = [float(sub[f]["spearman_rho"]) if f in sub and sub[f]["spearman_rho"] != "" else np.nan for f in features]
        h = 0.38
        ax.barh(y - h / 2, pear, h, color="#4e79a7", label="Pearson r")
        ax.barh(y + h / 2, spear, h, color="#f28e2b", label="Spearman rho")
        ax.axvline(0.0, color="#333333", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(features, fontsize=8)
        ax.set_xlabel("Correlation with delta_error")
        n = len([r for r in delta if scope == "all" or r["projection"] == scope])
        ax.set_title(f"scope = {scope} (n={n})")
        ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Correlation between delta_error (err_INT4 - err_E2M1) and weight features", y=1.0)
    fig.tight_layout()
    _save(fig, fig_dir, "fig07b_correlation_bars")


def plot_group_size(root, fig_dir):
    rows = _read_csv(os.path.join(root, "results", "ablation", "ablation_summary.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = {"e2m1": "#59a14f", "int4_signed": "#e15759"}
    labels = {"e2m1": "E2M1", "int4_signed": "Signed INT4"}
    for fmt in ["e2m1", "int4_signed"]:
        sub = sorted([r for r in rows if r["element_format"] == fmt], key=lambda r: int(r["group_size"]))
        gs = [int(r["group_size"]) for r in sub]
        mean = [float(r["mean_relative_l2_percent"]) for r in sub]
        std = [float(r["std_relative_l2_percent"]) for r in sub]
        worst = [float(r["worst_relative_l2_percent"]) for r in sub]
        ax.errorbar(gs, mean, yerr=std, marker="o", capsize=3, linewidth=1.8,
                    color=colors[fmt], label=f"{labels[fmt]} mean +/- std")
        ax.plot(gs, worst, marker="^", linestyle=":", linewidth=1.2,
                color=colors[fmt], alpha=0.8, label=f"{labels[fmt]} worst")
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128])
    ax.set_xticklabels(["16", "32", "64", "128"])
    ax.set_xlabel("Group size (elements per E4M3 scale)")
    ax.set_ylabel("Relative L2 error (%)")
    ax.set_title("Group-size ablation (G32 E4M3 five candidates, 36 reproduction matrices)")
    ax.legend(frameon=True, framealpha=0.9, fontsize=8, ncol=2)
    _save(fig, fig_dir, "fig08_group_size_ablation")


def plot_pareto(root, fig_dir):
    rows = _read_csv(os.path.join(root, "results", "ablation", "ablation_summary.csv"))
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    colors = {"e2m1": "#59a14f", "int4_signed": "#e15759"}
    markers = {"e2m1": "o", "int4_signed": "s"}
    labels = {"e2m1": "E2M1", "int4_signed": "Signed INT4"}
    for r in rows:
        fmt = r["element_format"]
        x = float(r["total_storage_gib_all_weights"])
        y = float(r["mean_relative_l2_percent"])
        ax.scatter(x, y, s=65, color=colors[fmt], marker=markers[fmt], zorder=3)
        ax.annotate(f"{labels[fmt]} G{r['group_size']}", (x, y),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    # Pareto frontier: sort by storage ascending, keep decreasing error
    pts = sorted([(float(r["total_storage_gib_all_weights"]), float(r["mean_relative_l2_percent"]),
                   r) for r in rows])
    frontier = []
    best = float("inf")
    for x, y, r in pts:
        if y < best:
            frontier.append((x, y, r))
            best = y
    ax.plot([p[0] for p in frontier], [p[1] for p in frontier],
            color="#444444", linestyle="--", linewidth=1.2, label="Pareto frontier", zorder=1)
    for fmt in ["e2m1", "int4_signed"]:
        ax.scatter([], [], color=colors[fmt], marker=markers[fmt], label=labels[fmt])
    ax.set_xlabel("Theoretical total storage for all 30,720 expert matrices (GiB)")
    ax.set_ylabel("Mean relative L2 error (%)")
    ax.set_title("Theoretical storage vs. reconstruction error (4-bit weight QDQ)")
    ax.legend(frameon=True, framealpha=0.9, fontsize=8)
    _save(fig, fig_dir, "fig09_storage_pareto")


def plot_oracle(root, fig_dir):
    rows = _read_csv(os.path.join(root, "results", "extended", "mixed_format_summary.csv"))
    sub = [r for r in rows if r["scope"] == "all"]
    order = ["all_int4", "all_e2m1", "oracle"]
    labels = {"all_int4": "All Signed INT4", "all_e2m1": "All E2M1", "oracle": "Oracle Mixed"}
    by = {r["method"]: r for r in sub}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(3)
    mean_vals = [float(by[k]["mean_error"]) for k in order]
    max_vals = [float(by[k]["max_error"]) for k in order]
    colors = ["#e15759", "#59a14f", "#4e79a7"]
    axes[0].bar(x, mean_vals, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[k] for k in order])
    axes[0].set_ylabel("Mean relative L2 error (%)")
    axes[0].set_title("Mean error (960 matrices)")
    for i, v in enumerate(mean_vals):
        axes[0].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].bar(x, max_vals, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels[k] for k in order])
    axes[1].set_ylabel("Maximum relative L2 error (%)")
    axes[1].set_title("Worst-case error")
    for i, v in enumerate(max_vals):
        axes[1].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    r = by["oracle"]
    fig.suptitle(
        "Oracle mixed format (offline ideal using known per-matrix errors) vs. fixed formats\n"
        f"Oracle selection: INT4 {100*float(r['selected_int4_ratio']):.1f}%, "
        f"E2M1 {100*float(r['selected_e2m1_ratio']):.1f}%",
        y=1.04,
    )
    fig.tight_layout()
    _save(fig, fig_dir, "fig10_oracle_mixed_format")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    args = ap.parse_args()
    _style()
    root = args.out_root
    fig_dir = os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_reproduction(root, fig_dir)
    rows, by = _load_ext(root)
    plot_core_layer(root, fig_dir, by)
    plot_projection_layer(root, fig_dir, by)
    plot_projection_boxplot(root, fig_dir, by)
    plot_layer_expert_heatmap(root, fig_dir, by)
    plot_int4_vs_e2m1(root, fig_dir)
    plot_feature_correlation(root, fig_dir)
    plot_group_size(root, fig_dir)
    plot_pareto(root, fig_dir)
    plot_oracle(root, fig_dir)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
