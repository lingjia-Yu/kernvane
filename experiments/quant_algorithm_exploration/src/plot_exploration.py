"""Generate core exploration figures (precision vs selection granularity, storage tradeoff)."""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DEFAULT = "/data/experiments/quant_algorithm_exploration"
GRAN_ORDER = ["matrix", "row", "chunk_512", "chunk_256", "chunk_128", "chunk_64", "base_block"]


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(v, default=float("nan")):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--stage-dir", default=None)
    args = ap.parse_args()
    root = args.out_root
    stage_dir = args.stage_dir or os.path.join(root, "results", "main_960")
    fig_dir = os.path.join(root, "figures")
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "legend.fontsize": 8.5, "axes.unicode_minus": False,
    })
    curve = _read(os.path.join(stage_dir, "mixed_precision_curve.csv"))
    fixed = _read(os.path.join(stage_dir, "fixed_summary.csv"))
    fixed_i4 = {int(r["group_size"]): _f(r["mean"]) for r in fixed if r["method"] == "fixed_int4"}
    colors = {16: "#4e79a7", 32: "#59a14f", 64: "#e15759"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), sharey=True)
    for ax, mode in zip(axes, ["independent", "shared"]):
        for G in [16, 32, 64]:
            rows = [r for r in curve if r["scale_mode"] == mode and int(r["group_size"]) == G]
            # canonical ordering: map chunk_64 with base_block alias to base_block for G64
            def grank(r):
                gran = r["selection_granularity"]
                aliases = str(r.get("granularity_aliases", "")).split("|")
                if "base_block" in aliases:
                    return len(GRAN_ORDER) - 1
                if gran in GRAN_ORDER:
                    return GRAN_ORDER.index(gran)
                return len(GRAN_ORDER) - 2
            rows = sorted(rows, key=grank)
            xs = [grank(r) for r in rows]
            ys = [_f(r["mean_relative_l2_percent"]) for r in rows]
            ax.plot(xs, ys, marker="o", linewidth=1.8, color=colors[G], label=f"Mixed G{G}")
            ax.axhline(fixed_i4.get(G, np.nan), color=colors[G], linestyle="--", linewidth=0.9, alpha=0.6,
                       label=f"Fixed INT4 G{G}")
        ax.set_xticks(range(len(GRAN_ORDER)))
        ax.set_xticklabels(["Matrix", "Row", "512", "256", "128", "64", "Base Block"], rotation=25, ha="right")
        ax.set_xlabel("Format selection granularity (weights per selection unit)")
        ax.set_ylabel("Mean relative L2 error (%)")
        ax.set_title(f"Ordinary Mixed INT4/FP4 — {mode} matrix scales (960 matrices)")
        ax.legend(frameon=True, framealpha=0.9, fontsize=7, ncol=2)
    fig.suptitle("Precision gain vs. format-selection granularity (G16/G32/G64, E4M3 five candidates)", y=1.02)
    fig.tight_layout()
    _save(fig, fig_dir, "fig01_precision_vs_granularity")

    # Unified storage/error candidates
    uni = _read(os.path.join(stage_dir, "unified_comparison.csv"))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    family_styles = {
        "fixed": ("#7f7f7f", "x"),
        "ordinary_mixed": ("#4e79a7", "o"),
        "sign_bit_reuse": ("#17becf", "s"),
        "outlier_aware_int4": ("#e15759", "^"),
        "adaptive_group_size": ("#f28e2b", "D"),
    }
    for fam, (color, marker) in family_styles.items():
        rs = [r for r in uni if r["family"] == fam]
        if not rs:
            continue
        xs = [_f(r["bits_per_weight"]) for r in rs]
        ys = [_f(r["mean"]) for r in rs]
        ax.scatter(xs, ys, s=28, alpha=0.65, color=color, marker=marker, label=fam)
    # annotate key block-level points
    def annotate_if_match(family, method_prefix, G, gran, text):
        matches = [r for r in uni if r["family"] == family and str(r["method"]).startswith(method_prefix)
                   and int(_f(r["group_size"], -1)) == G and r["selection_granularity"] == gran]
        if matches:
            r = matches[0]
            ax.annotate(text, (_f(r["bits_per_weight"]), _f(r["mean"])),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
    annotate_if_match("ordinary_mixed", "ordinary_mixed_independent", 32, "base_block", "Mixed G32 block")
    annotate_if_match("ordinary_mixed", "ordinary_mixed_independent", 64, "chunk_64", "Mixed G64 block")
    annotate_if_match("sign_bit_reuse", "sign_bit_reuse_mixed", 32, "base_block", "Sign-bit G32 block")
    ax.set_xlabel("Theoretical bits per weight")
    ax.set_ylabel("Mean relative L2 error (%)")
    ax.set_title("Candidate methods: theoretical storage vs. mean weight reconstruction error")
    ax.legend(frameon=True, framealpha=0.9, fontsize=8)
    fig.tight_layout()
    _save(fig, fig_dir, "fig02_storage_error_tradeoff")
    print("exploration figures written to", fig_dir)


if __name__ == "__main__":
    main()
