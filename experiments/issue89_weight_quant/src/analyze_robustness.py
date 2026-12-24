"""Robustness analyses for Issue #89 correlation, group-size and near-tie checks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from analyze import FEATURE_COLUMNS, _pearson, _spearman, _read_csv, _write_csv

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"
PROJ_ORDER = ["gate", "up", "down"]
EXT_LAYERS = list(range(40))
EXT_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]
GROUP_SIZES = [16, 32, 64, 128]


def _f(v):
    return float(v)


def _key(r):
    return (int(r["layer"]), int(r["expert"]), r["projection"])


def _corr_rows(records: List[dict], subset_name: str) -> List[dict]:
    out = []
    if not records:
        return out
    delta = np.array([r["delta_error"] for r in records], dtype=np.float64)
    for feat in FEATURE_COLUMNS:
        x = np.array([r[feat] for r in records], dtype=np.float64)
        out.append({
            "subset": subset_name,
            "n": len(records),
            "feature": feat,
            "pearson_r": _pearson(x, delta),
            "spearman_rho": _spearman(x, delta),
            "delta_mean": float(delta.mean()),
            "delta_median": float(np.median(delta)),
            "int4_wins": int(np.sum(delta < 0)),
            "e2m1_wins": int(np.sum(delta > 0)),
        })
    return out


def _load_original_g32_records(root: str) -> List[dict]:
    ext = _read_csv(os.path.join(root, "results", "extended", "extended_results.csv"))
    stats = _read_csv(os.path.join(root, "results", "extended", "weight_statistics.csv"))
    stat_by = {_key(r): r for r in stats}
    err = defaultdict(dict)
    for r in ext:
        err[_key(r)][r["method_id"]] = _f(r["relative_l2_percent"])
    base_records = []
    for k in sorted(err):
        if "07" not in err[k] or "09" not in err[k]:
            continue
        st = stat_by.get(k)
        if not st:
            continue
        e2 = err[k]["07"]
        i4 = err[k]["09"]
        rec = {
            "layer": k[0], "expert": k[1], "projection": k[2],
            "error_e2m1": e2, "error_int4": i4,
            "delta_error": i4 - e2,
            "winner": "e2m1" if i4 - e2 > 0 else ("int4" if i4 - e2 < 0 else "tie"),
        }
        for feat in FEATURE_COLUMNS:
            if feat in st and st[feat] != "":
                rec[feat] = _f(st[feat])
        base_records.append(rec)
    return base_records


def analyze_correlation_robustness(root: str):
    base_records = _load_original_g32_records(root)

    n = len(base_records)
    drop_n = int(round(0.01 * n))  # 10 of 960
    by_abs = sorted(base_records, key=lambda r: abs(r["delta_error"]), reverse=True)
    drop_top1_abs = {(_key(r)) for r in by_abs[:drop_n]}
    drop_top1_pos = {(_key(r)) for r in sorted(base_records, key=lambda r: r["delta_error"], reverse=True)[:drop_n]}

    subsets = {
        "all": base_records,
        "drop_L25_E0": [r for r in base_records if not (r["layer"] == 25 and r["expert"] == 0)],
        "drop_L39": [r for r in base_records if r["layer"] != 39],
        "drop_top1pct_abs_delta": [r for r in base_records if _key(r) not in drop_top1_abs],
        "drop_top1pct_positive_delta": [r for r in base_records if _key(r) not in drop_top1_pos],
    }
    out_rows = []
    for name, recs in subsets.items():
        out_rows.extend(_corr_rows(recs, name))
    out_dir = os.path.join(root, "results", "robustness")
    _write_csv(os.path.join(out_dir, "correlation_robustness.csv"), out_rows,
               ["subset", "n", "feature", "pearson_r", "spearman_rho",
                "delta_mean", "delta_median", "int4_wins", "e2m1_wins"])
    summary = {}
    for name, recs in subsets.items():
        d = np.array([r["delta_error"] for r in recs])
        summary[name] = {
            "n": len(recs),
            "delta_mean": float(d.mean()),
            "delta_median": float(np.median(d)),
            "delta_std": float(d.std()),
            "int4_wins": int(np.sum(d < 0)),
            "e2m1_wins": int(np.sum(d > 0)),
        }
    summary["dropped"] = {
        "top1pct_abs_delta_n": drop_n,
        "top1pct_abs_delta_locations": [
            {"layer": r["layer"], "expert": r["expert"], "projection": r["projection"],
             "delta_error": r["delta_error"]}
            for r in by_abs[:drop_n]
        ],
    }
    with open(os.path.join(out_dir, "correlation_robustness_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[robustness] subset summaries:", json.dumps(summary, indent=2))
    return base_records


def analyze_random_experts(root: str):
    out_dir = os.path.join(root, "results", "robustness")
    rows = _read_csv(os.path.join(out_dir, "random_experts_results.csv"))
    stats = _read_csv(os.path.join(out_dir, "random_experts_stats.csv"))
    stat_by = {_key(r): r for r in stats}
    err = defaultdict(dict)
    for r in rows:
        err[_key(r)][r["method_id"]] = _f(r["relative_l2_percent"])
    records = []
    for k in sorted(err):
        if "07" not in err[k] or "09" not in err[k]:
            continue
        st = stat_by.get(k)
        if not st:
            continue
        e2 = err[k]["07"]
        i4 = err[k]["09"]
        rec = {
            "layer": k[0], "expert": k[1], "projection": k[2],
            "error_e2m1": e2, "error_int4": i4,
            "delta_error": i4 - e2,
            "winner": "e2m1" if i4 - e2 > 0 else ("int4" if i4 - e2 < 0 else "tie"),
        }
        for feat in FEATURE_COLUMNS:
            if feat in st and st[feat] != "":
                rec[feat] = _f(st[feat])
        records.append(rec)
    _write_csv(os.path.join(out_dir, "random_experts_delta.csv"), records,
               ["layer", "expert", "projection", "error_e2m1", "error_int4",
                "delta_error", "winner"] + FEATURE_COLUMNS)
    corr_rows = []
    scopes = {"all": records}
    for proj in PROJ_ORDER:
        scopes[proj] = [r for r in records if r["projection"] == proj]
    for scope, recs in scopes.items():
        d = np.array([r["delta_error"] for r in recs], dtype=np.float64)
        for feat in FEATURE_COLUMNS:
            x = np.array([r[feat] for r in recs], dtype=np.float64)
            corr_rows.append({
                "scope": scope, "n": len(recs), "feature": feat,
                "pearson_r": _pearson(x, d), "spearman_rho": _spearman(x, d),
            })
    _write_csv(os.path.join(out_dir, "random_experts_correlation.csv"), corr_rows,
               ["scope", "n", "feature", "pearson_r", "spearman_rho"])
    d = np.array([r["delta_error"] for r in records])
    with open(os.path.join(out_dir, "random_experts_summary.json"), "w") as f:
        json.dump({
            "n": len(records),
            "mean_delta": float(d.mean()), "median_delta": float(np.median(d)),
            "int4_wins": int(np.sum(d < 0)), "e2m1_wins": int(np.sum(d > 0)),
            "ties": int(np.sum(d == 0)),
            "max_delta": float(d.max()), "min_delta": float(d.min()),
        }, f, indent=2)
    print("[robustness] random experts n=", len(records),
          "int4_wins=", int(np.sum(d < 0)), "mean_delta=", float(d.mean()))


def analyze_group_size(root: str):
    out_dir = os.path.join(root, "results", "robustness")
    sweep = _read_csv(os.path.join(out_dir, "group_size_sweep_960.csv"))
    stats = _read_csv(os.path.join(root, "results", "extended", "weight_statistics.csv"))
    stat_by = {_key(r): r for r in stats}
    features_by_key = {}
    for k, st in stat_by.items():
        features_by_key[k] = {feat: _f(st[feat]) for feat in FEATURE_COLUMNS if feat in st and st[feat] != ""}

    records_by_g = {G: [] for G in GROUP_SIZES}
    detail_rows = []
    for r in sweep:
        k = _key(r)
        feats = features_by_key.get(k, {})
        drow = {"layer": k[0], "expert": k[1], "projection": k[2]}
        for G in GROUP_SIZES:
            e2 = _f(r[f"e2m1_g{G}"])
            i4 = _f(r[f"int4_g{G}"])
            drow[f"e2m1_g{G}"] = e2
            drow[f"int4_g{G}"] = i4
            drow[f"delta_g{G}"] = i4 - e2
            rec = {
                "layer": k[0], "expert": k[1], "projection": k[2],
                "group_size": G, "error_e2m1": e2, "error_int4": i4,
                "delta_error": i4 - e2,
                "winner": "e2m1" if i4 - e2 > 0 else ("int4" if i4 - e2 < 0 else "tie"),
            }
            rec.update(feats)
            records_by_g[G].append(rec)
        detail_rows.append(drow)
    _write_csv(os.path.join(out_dir, "group_size_delta.csv"), detail_rows,
               ["layer", "expert", "projection"] + [f"{p}_g{G}" for G in GROUP_SIZES for p in ["e2m1", "int4", "delta"]])

    summary_rows = []
    corr_rows = []
    for G in GROUP_SIZES:
        recs = records_by_g[G]
        e2 = np.array([r["error_e2m1"] for r in recs])
        i4 = np.array([r["error_int4"] for r in recs])
        delta = np.array([r["delta_error"] for r in recs])
        best = np.minimum(e2, i4)
        w_int4 = int(np.sum(delta < 0))
        w_e2m1 = int(np.sum(delta > 0))
        ties = int(np.sum(delta == 0))
        worst_pos = max(recs, key=lambda r: r["delta_error"])
        worst_neg = min(recs, key=lambda r: r["delta_error"])
        summary_rows.append({
            "group_size": G, "n": len(recs),
            "mean_e2m1": float(e2.mean()), "mean_int4": float(i4.mean()),
            "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
            "std_delta": float(delta.std()), "min_delta": float(delta.min()), "max_delta": float(delta.max()),
            "int4_wins": w_int4, "e2m1_wins": w_e2m1, "ties": ties,
            "int4_win_rate": w_int4 / len(recs),
            "max_e2m1_error": float(e2.max()), "max_int4_error": float(i4.max()),
            "oracle_mean_error": float(best.mean()), "oracle_max_error": float(best.max()),
            "oracle_int4_ratio": w_int4 / len(recs),
            "worst_e2m1_better_layer": worst_pos["layer"],
            "worst_e2m1_better_expert": worst_pos["expert"],
            "worst_e2m1_better_projection": worst_pos["projection"],
            "worst_e2m1_better_delta": worst_pos["delta_error"],
            "worst_int4_better_layer": worst_neg["layer"],
            "worst_int4_better_expert": worst_neg["expert"],
            "worst_int4_better_projection": worst_neg["projection"],
            "worst_int4_better_delta": worst_neg["delta_error"],
        })
        for scope in ["all"] + PROJ_ORDER:
            sub = recs if scope == "all" else [r for r in recs if r["projection"] == scope]
            d = np.array([r["delta_error"] for r in sub])
            for feat in FEATURE_COLUMNS:
                x = np.array([r[feat] for r in sub])
                corr_rows.append({
                    "group_size": G, "scope": scope, "n": len(sub), "feature": feat,
                    "pearson_r": _pearson(x, d), "spearman_rho": _spearman(x, d),
                })
    _write_csv(os.path.join(out_dir, "group_size_delta_summary.csv"), summary_rows,
               ["group_size", "n", "mean_e2m1", "mean_int4", "mean_delta", "median_delta",
                "std_delta", "min_delta", "max_delta", "int4_wins", "e2m1_wins", "ties",
                "int4_win_rate", "max_e2m1_error", "max_int4_error", "oracle_mean_error",
                "oracle_max_error", "oracle_int4_ratio", "worst_e2m1_better_layer",
                "worst_e2m1_better_expert", "worst_e2m1_better_projection",
                "worst_e2m1_better_delta", "worst_int4_better_layer",
                "worst_int4_better_expert", "worst_int4_better_projection",
                "worst_int4_better_delta"])
    _write_csv(os.path.join(out_dir, "group_size_correlation.csv"), corr_rows,
               ["group_size", "scope", "n", "feature", "pearson_r", "spearman_rho"])
    print("[robustness] group size delta summary:")
    for r in summary_rows:
        print(f"  G{r['group_size']}: all_e2m1={r['mean_e2m1']:.4f} all_int4={r['mean_int4']:.4f} "
              f"mean_delta={r['mean_delta']:.4f} int4_wins={r['int4_wins']}/960 "
              f"max_e2m1={r['max_e2m1_error']:.4f} max_int4={r['max_int4_error']:.4f}")
    return records_by_g


# ---------------------------------------------------------------------------
# Near-tie band composition and simple classifiers
# ---------------------------------------------------------------------------
LOGREG_FEATURES = [f for f in FEATURE_COLUMNS if f not in ("zero_ratio", "zero_block_ratio")]


def _auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # rank-based AUC, average ties
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j + 1)
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _balanced_accuracy(y_true, y_pred) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float((y_pred[pos] == 1).mean()) if pos.any() else float("nan")
    tnr = float((y_pred[neg] == 0).mean()) if neg.any() else float("nan")
    if math.isnan(tpr) or math.isnan(tnr):
        return float("nan")
    return 0.5 * (tpr + tnr)


def _metrics(y_true, y_pred, scores=None):
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    pos = y_true == 1
    neg = y_true == 0
    tp = int(((y_pred == 1) & pos).sum())
    fp = int(((y_pred == 1) & neg).sum())
    fn = int(((y_pred == 0) & pos).sum())
    tn = int(((y_pred == 0) & neg).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return {
        "n": int(n), "n_pos_e2m1": int(pos.sum()), "n_neg_int4": int(neg.sum()),
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": _balanced_accuracy(y_true, y_pred),
        "auc_e2m1": _auc(y_true, scores) if scores is not None else float("nan"),
        "precision_e2m1": precision, "recall_e2m1": recall,
    }


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    sw = np.ones(n, dtype=np.float64)
    n_pos = y.sum()
    n_neg = n - n_pos
    if n_pos > 0:
        sw[y == 1] = n / (2.0 * n_pos)
    if n_neg > 0:
        sw[y == 0] = n / (2.0 * n_neg)
    w = np.zeros(d + 1, dtype=np.float64)
    penalty = np.ones(d + 1, dtype=np.float64)
    penalty[0] = 0.0
    for _ in range(30):
        z = np.clip(Xb @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xb.T @ (sw * (p - y)) + l2 * penalty * w
        weights = sw * np.clip(p * (1 - p), 1e-8, None)
        H = (Xb * weights[:, None]).T @ Xb + l2 * np.diag(penalty)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.linalg.norm(step) < 1e-9:
            break
    return w


def _predict_logistic(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.hstack([np.ones((X.shape[0], 1)), X])
    z = np.clip(Xb @ w, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_threshold(x: np.ndarray, y: np.ndarray) -> float:
    # predict y=1 (E2M1 better) if x >= threshold
    uniq = np.unique(x)
    best_t, best_score = float("inf"), -1.0
    for t in uniq:
        pred = (x >= t).astype(int)
        score = _balanced_accuracy(y, pred)
        if not math.isnan(score) and score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def analyze_classification(root: str, records_by_g: Dict[int, List[dict]]):
    out_dir = os.path.join(root, "results", "robustness")
    band_rows = []
    metric_rows = []
    pred_rows = []
    for G in GROUP_SIZES:
        recs = records_by_g[G]
        n = len(recs)
        y = np.array([1 if r["winner"] == "e2m1" else 0 for r in recs], dtype=int)
        delta = np.array([r["delta_error"] for r in recs], dtype=np.float64)
        absd = np.abs(delta)
        layers = np.array([r["layer"] for r in recs])

        # bands: fixed absolute pp and quantile-based
        for band_name, lo, hi in [
            ("fixed_abs_lt_0.05", 0.0, 0.05),
            ("fixed_0.05_to_0.10", 0.05, 0.10),
            ("fixed_0.10_to_0.20", 0.10, 0.20),
            ("fixed_ge_0.20", 0.20, float("inf")),
        ]:
            mask = (absd >= lo) & (absd < hi)
            band_rows.append({
                "group_size": G, "band_type": "fixed_pp", "band": band_name,
                "n": int(mask.sum()),
                "abs_delta_min": float(absd[mask].min()) if mask.any() else "",
                "abs_delta_max": float(absd[mask].max()) if mask.any() else "",
                "e2m1_wins": int((y[mask] == 1).sum()), "int4_wins": int((y[mask] == 0).sum()),
                "e2m1_share": float(y[mask].mean()) if mask.any() else "",
                "mean_delta": float(delta[mask].mean()) if mask.any() else "",
            })
        qs = np.quantile(absd, [0.10, 0.25, 0.50])
        qbins = [
            ("q00_to_q10", 0.0, qs[0]),
            ("q10_to_q25", qs[0], qs[1]),
            ("q25_to_q50", qs[1], qs[2]),
            ("q50_to_q100", qs[2], float("inf")),
        ]
        for band_name, lo, hi in qbins:
            mask = (absd >= lo) & (absd < hi) if hi < float("inf") else (absd >= lo)
            band_rows.append({
                "group_size": G, "band_type": "quantile_abs_delta", "band": band_name,
                "n": int(mask.sum()),
                "abs_delta_min": float(absd[mask].min()) if mask.any() else "",
                "abs_delta_max": float(absd[mask].max()) if mask.any() else "",
                "e2m1_wins": int((y[mask] == 1).sum()), "int4_wins": int((y[mask] == 0).sum()),
                "e2m1_share": float(y[mask].mean()) if mask.any() else "",
                "mean_delta": float(delta[mask].mean()) if mask.any() else "",
            })

        # 5-fold grouped by layer (layer % 5) out-of-fold predictions
        fold = layers % 5
        feat_mat = np.array([[r[f] for f in LOGREG_FEATURES] for r in recs], dtype=np.float64)
        feat_mat = np.nan_to_num(feat_mat, nan=0.0, posinf=0.0, neginf=0.0)
        x_strong = np.array([r["block_absmax_over_block_mean_abs_mean"] for r in recs], dtype=np.float64)
        pred_thresh = np.zeros(n, dtype=int)
        pred_log = np.zeros(n, dtype=int)
        prob_log = np.zeros(n, dtype=np.float64)
        for k in range(5):
            tr = fold != k
            te = ~tr
            t = _fit_threshold(x_strong[tr], y[tr])
            pred_thresh[te] = (x_strong[te] >= t).astype(int)
            mu = feat_mat[tr].mean(axis=0)
            sd = feat_mat[tr].std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            Xtr = (feat_mat[tr] - mu) / sd
            Xte = (feat_mat[te] - mu) / sd
            w = _fit_logistic(Xtr, y[tr])
            p = _predict_logistic(w, Xte)
            prob_log[te] = p
            pred_log[te] = (p >= 0.5).astype(int)

        for i, r in enumerate(recs):
            pred_rows.append({
                "group_size": G, "layer": r["layer"], "expert": r["expert"],
                "projection": r["projection"], "delta_error": r["delta_error"],
                "winner": r["winner"], "y_e2m1": int(y[i]),
                "strong_feature": float(x_strong[i]),
                "threshold_pred_e2m1": int(pred_thresh[i]),
                "logistic_prob_e2m1": float(prob_log[i]),
                "logistic_pred_e2m1": int(pred_log[i]),
            })

        # metrics overall and near-tie subsets
        subsets = {
            "all": np.ones(n, dtype=bool),
            "near_tie_10pct_abs_delta": absd <= qs[0],
            "near_tie_25pct_abs_delta": absd <= qs[1],
        }
        for sub_name, mask in subsets.items():
            yt = y[mask]
            preds = {
                "majority_int4": np.zeros(int(mask.sum()), dtype=int),
                "threshold_feature": pred_thresh[mask],
                "logistic_features": pred_log[mask],
            }
            scores = {
                "majority_int4": None,
                "threshold_feature": x_strong[mask],
                "logistic_features": prob_log[mask],
            }
            for model, yp in preds.items():
                m = _metrics(yt, yp, scores[model])
                m.update({"group_size": G, "model": model, "subset": sub_name})
                metric_rows.append(m)

    _write_csv(os.path.join(out_dir, "classification_near_tie_bands.csv"), band_rows,
               ["group_size", "band_type", "band", "n", "abs_delta_min", "abs_delta_max",
                "e2m1_wins", "int4_wins", "e2m1_share", "mean_delta"])
    metric_fields = ["group_size", "model", "subset", "n", "n_pos_e2m1", "n_neg_int4",
                     "accuracy", "balanced_accuracy", "auc_e2m1", "precision_e2m1", "recall_e2m1"]
    _write_csv(os.path.join(out_dir, "classification_metrics.csv"), metric_rows, metric_fields)
    _write_csv(os.path.join(out_dir, "classification_predictions.csv"), pred_rows,
               ["group_size", "layer", "expert", "projection", "delta_error", "winner",
                "y_e2m1", "strong_feature", "threshold_pred_e2m1", "logistic_prob_e2m1",
                "logistic_pred_e2m1"])
    print("[robustness] classification near-tie metrics (G32):")
    for r in metric_rows:
        if r["group_size"] == 32:
            print(f"  {r['subset']:24s} {r['model']:18s} n={r['n']} acc={r['accuracy']:.3f} "
                  f"bacc={r['balanced_accuracy']:.3f} auc={r['auc_e2m1']:.3f}")


def _load_random_records(root: str) -> List[dict]:
    rows = _read_csv(os.path.join(root, "results", "robustness", "random_experts_delta.csv"))
    out = []
    for r in rows:
        rec = {
            "layer": int(r["layer"]), "expert": int(r["expert"]), "projection": r["projection"],
            "error_e2m1": _f(r["error_e2m1"]), "error_int4": _f(r["error_int4"]),
            "delta_error": _f(r["delta_error"]), "winner": r["winner"],
        }
        for feat in FEATURE_COLUMNS:
            rec[feat] = _f(r[feat]) if r.get(feat, "") != "" else float("nan")
        out.append(rec)
    return out


def analyze_external_classification(root: str, original_records: List[dict] = None):
    if original_records is None:
        original_records = _load_original_g32_records(root)
    random_records = _load_random_records(root)
    out_dir = os.path.join(root, "results", "robustness")

    def _xy(recs):
        y = np.array([1 if r["winner"] == "e2m1" else 0 for r in recs], dtype=int)
        X = np.array([[float(r.get(f, float("nan"))) for f in LOGREG_FEATURES] for r in recs], dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        x_strong = np.array([float(r.get("block_absmax_over_block_mean_abs_mean", 0.0)) for r in recs], dtype=np.float64)
        delta = np.array([float(r["delta_error"]) for r in recs], dtype=np.float64)
        return y, X, x_strong, delta

    metric_rows = []
    pred_rows = []
    for train_name, test_name, train_recs, test_recs in [
        ("original_8_experts", "random_8_experts", original_records, random_records),
        ("random_8_experts", "original_8_experts", random_records, original_records),
    ]:
        y_tr, X_tr, x_tr, _ = _xy(train_recs)
        y_te, X_te, x_te, d_te = _xy(test_recs)
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Xtr = (X_tr - mu) / sd
        Xte = (X_te - mu) / sd
        t = _fit_threshold(x_tr, y_tr)
        w = _fit_logistic(Xtr, y_tr)
        p = _predict_logistic(w, Xte)
        preds = {
            "majority_int4": np.zeros(len(y_te), dtype=int),
            "threshold_feature": (x_te >= t).astype(int),
            "logistic_features": (p >= 0.5).astype(int),
        }
        scores = {
            "majority_int4": None,
            "threshold_feature": x_te,
            "logistic_features": p,
        }
        absd = np.abs(d_te)
        qs = np.quantile(absd, [0.10, 0.25])
        subsets = {
            "all": np.ones(len(y_te), dtype=bool),
            "near_tie_10pct_abs_delta": absd <= qs[0],
            "near_tie_25pct_abs_delta": absd <= qs[1],
        }
        for sub_name, mask in subsets.items():
            for model, yp in preds.items():
                m = _metrics(y_te[mask], yp[mask], scores[model][mask] if scores[model] is not None else None)
                m.update({"train_set": train_name, "test_set": test_name,
                          "model": model, "subset": sub_name,
                          "train_threshold": t if model == "threshold_feature" else ""})
                metric_rows.append(m)
        if train_name == "original_8_experts":
            for i, r in enumerate(test_recs):
                pred_rows.append({
                    "layer": r["layer"], "expert": r["expert"], "projection": r["projection"],
                    "delta_error": r["delta_error"], "winner": r["winner"],
                    "y_e2m1": int(y_te[i]), "strong_feature": float(x_te[i]),
                    "threshold_pred_e2m1": int(preds["threshold_feature"][i]),
                    "logistic_prob_e2m1": float(p[i]),
                    "logistic_pred_e2m1": int(preds["logistic_features"][i]),
                })
    _write_csv(os.path.join(out_dir, "external_expert_classification_metrics.csv"), metric_rows,
               ["train_set", "test_set", "model", "subset", "n", "n_pos_e2m1",
                "n_neg_int4", "accuracy", "balanced_accuracy", "auc_e2m1",
                "precision_e2m1", "recall_e2m1", "train_threshold"])
    _write_csv(os.path.join(out_dir, "external_expert_classification_predictions.csv"), pred_rows,
               ["layer", "expert", "projection", "delta_error", "winner", "y_e2m1",
                "strong_feature", "threshold_pred_e2m1", "logistic_prob_e2m1",
                "logistic_pred_e2m1"])
    print("[robustness] external classification (train original -> test random):")
    for r in metric_rows:
        if r["train_set"] == "original_8_experts":
            print(f"  {r['subset']:24s} {r['model']:18s} n={r['n']} acc={r['accuracy']:.3f} "
                  f"bacc={r['balanced_accuracy']:.3f} auc={r['auc_e2m1']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--stage", default="all", choices=["correlation", "random_experts", "group_size", "classification", "all"])
    args = ap.parse_args()
    root = args.out_root
    base_records = None
    if args.stage in ("correlation", "all"):
        base_records = analyze_correlation_robustness(root)
    if args.stage in ("random_experts", "all"):
        analyze_random_experts(root)
    records_by_g = None
    if args.stage in ("group_size", "classification", "all"):
        records_by_g = analyze_group_size(root)
    if args.stage in ("classification", "all"):
        analyze_classification(root, records_by_g)
        analyze_external_classification(root, base_records)


if __name__ == "__main__":
    main()
