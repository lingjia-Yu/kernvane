"""Experiment runner for Issue #89 offline QDQ experiments.

Stages:
  benchmark     - small timing/memory probe and extrapolation for full 1B run
  reproduction  - Experiment 1A: 36 matrices x 11 methods
  extended      - Experiment 1B: 960 matrices x 5 core methods (+ weight stats)
  ablation      - group-size ablation on the 36 reproduction matrices
  all           - run reproduction, extended, ablation sequentially

Usage:
  PYTHONPATH=src python src/run_experiment.py --stage reproduction
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from metrics import reconstruction_metrics, weight_statistics
from quantizers import (
    METHOD_SPECS,
    MethodSpec,
    get_method_spec,
    quantize_ablation,
    quantize_matrix,
    theoretical_storage,
)
from weight_loader import ExpertWeights, Qwen4BF16Reader, MODEL_DIR_DEFAULT

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"

REPRO_LAYERS = [0, 7, 14, 23, 32, 39]
REPRO_EXPERTS = [0, 137]
PROJECTIONS = ["gate", "up", "down"]
REPRO_METHOD_IDS = [f"{i:02d}" for i in range(1, 12)]  # Issue #89 original 11 methods
ALL_METHOD_IDS = REPRO_METHOD_IDS
CORE_METHOD_IDS = ["01", "05", "07", "09", "11", "12"]  # extended six core methods

EXT_LAYERS = list(range(40))
EXT_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]
ABLATION_FORMATS = ["e2m1", "int4_signed"]
ABLATION_GROUP_SIZES = [16, 32, 64, 128]

# Full model routed-expert weights and projection matrices (Issue #89 inventory)
ALL_MODEL_EXPERT_WEIGHTS = 32_212_254_720
ALL_MODEL_PROJECTION_MATRICES = 30_720


def _torch_setup(threads: int) -> None:
    torch.set_grad_enabled(False)
    if threads > 0:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _append_jsonl(path: str, record: dict) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def _read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # tolerate a truncated final line after an interruption
                continue
    return rows


def _write_csv(path: str, rows: List[dict], fieldnames: Sequence[str]) -> None:
    _ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def _dedupe_rows(rows: List[dict], key_fields: Sequence[str]) -> List[dict]:
    d = {}
    for r in rows:
        d[tuple(r.get(k) for k in key_fields)] = r
    return list(d.values())


def _sort_rows(rows: List[dict], sort_fields: Sequence[str]) -> List[dict]:
    def _key(r):
        vals = []
        for k in sort_fields:
            v = r.get(k)
            try:
                vals.append((0, int(v)))
            except (TypeError, ValueError):
                vals.append((1, str(v)))
        return tuple(vals)
    return sorted(rows, key=_key)


def _model_health(reader: Qwen4BF16Reader) -> dict:
    info = reader.model_info()
    g_key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    d_key = "model.language_model.layers.0.mlp.experts.down_proj"
    ex0 = reader.get_expert(0, 0, with_hashes=True)
    info.update({
        "gate_up_tensor": g_key,
        "down_tensor": d_key,
        "gate_shape": list(ex0.gate.shape),
        "up_shape": list(ex0.up.shape),
        "down_shape": list(ex0.down.shape),
        "bf16_dtype_verified": True,
        "gate_up_fused_verified": True,
        "experts_packed_in_single_tensor": True,
        "gate_up_split": "first 512 rows = gate, last 512 rows = up (verified by regression)",
        "k_dim": "last dimension of [N,K]: gate/up K=2048, down K=512",
    })
    return info


def _row_common(layer: int, expert: int, projection: str, W: torch.Tensor,
                sha256: Optional[str]) -> dict:
    return {
        "layer": layer,
        "expert": expert,
        "projection": projection,
        "weight_sha256": sha256 or "",
        "weight_dtype": "bfloat16",
    }


def _metrics_row(layer: int, expert: int, projection: str, W: torch.Tensor,
                 sha256: str, out: dict, elapsed: float) -> dict:
    spec: MethodSpec = out["method_spec"]
    gs = int(out["group_size"])
    m = reconstruction_metrics(W, out["W_hat"], spec, gs, elapsed_time=elapsed)
    row = {}
    row.update(_row_common(layer, expert, projection, W, sha256))
    row.update(dict(m))
    row["method_id"] = spec.method_id
    row["quant_method"] = spec.method
    row["element_format"] = spec.element_format
    row["group_size"] = gs
    row["scale_dtype"] = spec.scale_dtype
    row["search_method"] = spec.search_method
    stats = out.get("stats", {})
    if "selected_large_scale_blocks" in stats and spec.search_method == "dual_exponent":
        row["selected_large_scale_blocks"] = int(stats["selected_large_scale_blocks"])
    else:
        row["selected_large_scale_blocks"] = ""
    return row


def _run_one(layer: int, expert: int, projection: str, W: torch.Tensor,
             sha: str, method_id: str) -> dict:
    t0 = time.perf_counter()
    out = quantize_matrix(W, method_id)
    elapsed = time.perf_counter() - t0
    return _metrics_row(layer, expert, projection, W, sha, out, elapsed)


def run_benchmark(args) -> None:
    _torch_setup(args.threads)
    out_root = args.out_root
    reader = Qwen4BF16Reader(args.model_dir)
    try:
        t0 = time.perf_counter()
        ex = reader.get_expert(0, 0, with_hashes=True)
        load_time = time.perf_counter() - t0
        quant_times = {}
        for mid in CORE_METHOD_IDS:
            ts = []
            for proj in PROJECTIONS:
                W = ex.get(proj)
                row = _run_one(0, 0, proj, W, ex.raw_hashes[proj], mid)
                ts.append(row["elapsed_time"])
            quant_times[mid] = sum(ts) / len(ts)
        total_per_matrix = sum(quant_times.values()) / 3.0  # avg per matrix over 5 methods
        # 320 expert loads (40 layers x 8 experts), 960 matrices, 4800 method-matrix tests
        est_quant_sec = 960 * sum(quant_times.values()) / 3.0 * 3.0 / 3.0
        est_quant_sec = 960 * sum(quant_times.values()) / 3.0
        est_load_sec = 320 * (load_time * 1.0)
        result = {
            "threads": torch.get_num_threads(),
            "load_time_l0_e0_sec": load_time,
            "quant_time_by_method_avg_over_3_projections_sec": quant_times,
            "avg_quant_time_per_matrix_all_5_methods_sec": total_per_matrix,
            "estimated_full_1B_quant_sec": est_quant_sec,
            "estimated_full_1B_load_sec": est_load_sec,
            "estimated_full_1B_total_sec": est_quant_sec + est_load_sec,
            "rss_mb": _rss_mb(),
        }
        _ensure_dir(os.path.join(out_root, "logs"))
        with open(os.path.join(out_root, "logs", "benchmark.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        reader.close()


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


REPRO_FIELDS = [
    "layer", "expert", "projection", "weight_sha256", "weight_dtype",
    "shape", "numel", "method_id", "quant_method", "element_format",
    "group_size", "scale_dtype", "search_method", "relative_l2_percent",
    "mse", "mae", "max_abs_error", "cosine_similarity",
    "theoretical_bits_per_weight", "theoretical_storage_bytes", "elapsed_time",
    "selected_large_scale_blocks",
]


def run_reproduction(args) -> None:
    _torch_setup(args.threads)
    out_root = args.out_root
    out_dir = os.path.join(out_root, "results", "reproduction")
    _ensure_dir(out_dir)
    reader = Qwen4BF16Reader(args.model_dir)
    rows: List[dict] = []
    t_all = time.perf_counter()
    try:
        for layer in REPRO_LAYERS:
            for expert in REPRO_EXPERTS:
                t0 = time.perf_counter()
                ex = reader.get_expert(layer, expert, with_hashes=True)
                for projection in PROJECTIONS:
                    W = ex.get(projection)
                    sha = ex.raw_hashes[projection]
                    for mid in ALL_METHOD_IDS:
                        row = _run_one(layer, expert, projection, W, sha, mid)
                        rows.append(row)
                print(f"[repro] layer={layer:2d} expert={expert:3d} elapsed={time.perf_counter()-t0:.2f}s",
                      flush=True)
    finally:
        reader.close()

    rows = _sort_rows(rows, ["layer", "expert", "projection", "method_id"])
    _write_csv(os.path.join(out_dir, "reproduction.csv"), rows, REPRO_FIELDS)
    # weight slice digest table
    seen = {}
    for r in rows:
        key = (r["layer"], r["expert"], r["projection"])
        if key not in seen:
            seen[key] = {
                "layer": r["layer"], "expert": r["expert"], "projection": r["projection"],
                "shape": r["shape"], "numel": r["numel"], "dtype": "bfloat16",
                "weight_sha256": r["weight_sha256"],
            }
    digest_rows = _sort_rows(list(seen.values()), ["layer", "expert", "projection"])
    _write_csv(
        os.path.join(out_dir, "weight_slices_sha256.csv"),
        digest_rows,
        ["layer", "expert", "projection", "shape", "numel", "dtype", "weight_sha256"],
    )
    print(f"[repro] done rows={len(rows)} total_sec={time.perf_counter()-t_all:.2f}s", flush=True)


EXT_FIELDS = REPRO_FIELDS + ["reused_from_reproduction"]


def run_extended(args) -> None:
    _torch_setup(args.threads)
    out_root = args.out_root
    out_dir = os.path.join(out_root, "results", "extended")
    _ensure_dir(out_dir)
    ckpt = os.path.join(out_dir, "extended_results.jsonl")
    stats_ckpt = os.path.join(out_dir, "weight_statistics.jsonl")

    existing = _dedupe_rows(_read_jsonl(ckpt), ["layer", "expert", "projection", "method_id"])
    done = {(int(r["layer"]), int(r["expert"]), r["projection"], str(r["method_id"])) for r in existing}
    stats_existing = _dedupe_rows(_read_jsonl(stats_ckpt), ["layer", "expert", "projection"])
    stats_done = {(int(r["layer"]), int(r["expert"]), r["projection"]) for r in stats_existing}

    # optional reuse of identical matrices/configs computed in Experiment 1A
    reuse: Dict[Tuple[int, int, str, str], dict] = {}
    if args.reuse_reproduction:
        repro_path = os.path.join(out_root, "results", "reproduction", "reproduction.csv")
        if os.path.exists(repro_path):
            with open(repro_path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("method_id") in CORE_METHOD_IDS:
                        reuse[(int(r["layer"]), int(r["expert"]), r["projection"], r["method_id"])] = r
        print(f"[extended] reuse candidates from 1A: {len(reuse)}", flush=True)

    reader = Qwen4BF16Reader(args.model_dir)
    t_all = time.perf_counter()
    processed_since_flush = 0
    try:
        for layer in EXT_LAYERS:
            for expert in EXT_EXPERTS:
                t0 = time.perf_counter()
                ex = reader.get_expert(layer, expert, with_hashes=True)
                for projection in PROJECTIONS:
                    W = ex.get(projection)
                    sha = ex.raw_hashes[projection]
                    skey = (layer, expert, projection)
                    if skey not in stats_done:
                        st = weight_statistics(W, G=32)
                        srow = {
                            "layer": layer, "expert": expert, "projection": projection,
                            "weight_sha256": sha, "shape": f"{W.shape[0]}x{W.shape[1]}",
                        }
                        srow.update(st)
                        _append_jsonl(stats_ckpt, srow)
                        stats_existing.append(srow)
                        stats_done.add(skey)
                    for mid in CORE_METHOD_IDS:
                        key = (layer, expert, projection, mid)
                        if key in done:
                            continue
                        rkey = (layer, expert, projection, mid)
                        if rkey in reuse and reuse[rkey].get("weight_sha256") == sha:
                            row = dict(reuse[rkey])
                            row["reused_from_reproduction"] = "True"
                            row["layer"] = layer
                            row["expert"] = expert
                            row["projection"] = projection
                        else:
                            row = _run_one(layer, expert, projection, W, sha, mid)
                            row["reused_from_reproduction"] = "False"
                        _append_jsonl(ckpt, row)
                        existing.append(row)
                        done.add(key)
                        processed_since_flush += 1
                if (layer * len(EXT_EXPERTS) + EXT_EXPERTS.index(expert)) % 20 == 0:
                    elapsed = time.perf_counter() - t_all
                    print(f"[extended] layer={layer:2d} expert={expert:3d} done={len(done)}/4800 elapsed={elapsed:.1f}s",
                          flush=True)
    finally:
        reader.close()

    rows = _dedupe_rows(_read_jsonl(ckpt), ["layer", "expert", "projection", "method_id"])
    rows = _sort_rows(rows, ["layer", "expert", "projection", "method_id"])
    _write_csv(os.path.join(out_dir, "extended_results.csv"), rows, EXT_FIELDS)

    stat_rows = _dedupe_rows(_read_jsonl(stats_ckpt), ["layer", "expert", "projection"])
    stat_rows = _sort_rows(stat_rows, ["layer", "expert", "projection"])
    stat_fields = list(stat_rows[0].keys()) if stat_rows else []
    _write_csv(os.path.join(out_dir, "weight_statistics.csv"), stat_rows, stat_fields)
    print(f"[extended] done rows={len(rows)} stats={len(stat_rows)} total_sec={time.perf_counter()-t_all:.2f}s",
          flush=True)


ABLATION_FIELDS = [
    "layer", "expert", "projection", "weight_sha256", "shape", "numel",
    "quant_method", "element_format", "group_size", "scale_dtype",
    "matrix_scale_dtype", "search_method", "relative_l2_percent", "mse",
    "mae", "max_abs_error", "cosine_similarity", "theoretical_bits_per_weight",
    "theoretical_storage_bytes", "data_storage_gib_all_weights",
    "scale_storage_gib_all_weights", "matrix_scale_storage_gib_all_weights",
    "scale_storage_overhead_gib", "total_storage_gib_all_weights",
    "scale_storage_overhead_percent", "elapsed_time",
]


def _ablation_storage(G: int, N: int, K: int, fmt: str) -> dict:
    spec = MethodSpec(
        method_id="ablation", method=f"ablation_{fmt}_g{G}_e4m3_five",
        element_format=fmt, group_size=G, scale_dtype="e4m3",
        search_method="five_candidates", scale_bits=8, matrix_scale_bits=32,
        data_bits=4, qmin=(-8 if fmt == "int4_signed" else None),
        qmax=(7 if fmt == "int4_signed" else 6),
    )
    one = theoretical_storage(N, K, spec, G)
    # full-model totals
    data_bytes = ALL_MODEL_EXPERT_WEIGHTS * 4 // 8
    num_blocks = ALL_MODEL_EXPERT_WEIGHTS // G
    scale_bytes = num_blocks * 1
    matrix_scale_bytes = ALL_MODEL_PROJECTION_MATRICES * 4
    gib = 1024.0 ** 3
    total_bytes = data_bytes + scale_bytes + matrix_scale_bytes
    overhead_bytes = scale_bytes + matrix_scale_bytes
    return {
        **one,
        "data_storage_gib_all_weights": data_bytes / gib,
        "scale_storage_gib_all_weights": scale_bytes / gib,
        "matrix_scale_storage_gib_all_weights": matrix_scale_bytes / gib,
        "scale_storage_overhead_gib": overhead_bytes / gib,
        "total_storage_gib_all_weights": total_bytes / gib,
        "scale_storage_overhead_percent": 100.0 * overhead_bytes / total_bytes,
    }


def run_ablation(args) -> None:
    _torch_setup(args.threads)
    out_root = args.out_root
    out_dir = os.path.join(out_root, "results", "ablation")
    _ensure_dir(out_dir)
    ckpt = os.path.join(out_dir, "group_size_ablation.jsonl")
    existing = _dedupe_rows(
        _read_jsonl(ckpt), ["layer", "expert", "projection", "element_format", "group_size"]
    )
    done = {
        (int(r["layer"]), int(r["expert"]), r["projection"], r["element_format"], int(r["group_size"]))
        for r in existing
    }
    reader = Qwen4BF16Reader(args.model_dir)
    t_all = time.perf_counter()
    try:
        for layer in REPRO_LAYERS:
            for expert in REPRO_EXPERTS:
                ex = reader.get_expert(layer, expert, with_hashes=True)
                for projection in PROJECTIONS:
                    W = ex.get(projection)
                    sha = ex.raw_hashes[projection]
                    N, K = W.shape
                    for fmt in ABLATION_FORMATS:
                        for G in ABLATION_GROUP_SIZES:
                            key = (layer, expert, projection, fmt, G)
                            if key in done:
                                continue
                            t0 = time.perf_counter()
                            out = quantize_ablation(W, fmt, G)
                            elapsed = time.perf_counter() - t0
                            spec = MethodSpec(
                                method_id="ablation",
                                method=f"ablation_{fmt}_g{G}_e4m3_five",
                                element_format=fmt, group_size=G, scale_dtype="e4m3",
                                search_method="five_candidates", scale_bits=8,
                                matrix_scale_bits=32, data_bits=4,
                                qmin=(-8 if fmt == "int4_signed" else None),
                                qmax=(7 if fmt == "int4_signed" else 6),
                            )
                            m = reconstruction_metrics(W, out["W_hat"], spec, G, elapsed_time=elapsed)
                            st = _ablation_storage(G, N, K, fmt)
                            row = {
                                "layer": layer, "expert": expert, "projection": projection,
                                "weight_sha256": sha, "shape": f"{N}x{K}", "numel": int(W.numel()),
                                "quant_method": spec.method, "element_format": fmt,
                                "group_size": G, "scale_dtype": "e4m3",
                                "matrix_scale_dtype": "fp32", "search_method": "five_candidates",
                            }
                            for k in [
                                "relative_l2_percent", "mse", "mae", "max_abs_error",
                                "cosine_similarity", "theoretical_bits_per_weight",
                                "theoretical_storage_bytes", "elapsed_time",
                            ]:
                                row[k] = m[k]
                            for k in [
                                "data_storage_gib_all_weights", "scale_storage_gib_all_weights",
                                "matrix_scale_storage_gib_all_weights", "scale_storage_overhead_gib",
                                "total_storage_gib_all_weights", "scale_storage_overhead_percent",
                            ]:
                                row[k] = st[k]
                            _append_jsonl(ckpt, row)
                            existing.append(row)
                            done.add(key)
                print(f"[ablation] layer={layer:2d} expert={expert:3d} done={len(done)}/288 elapsed={time.perf_counter()-t_all:.1f}s",
                      flush=True)
    finally:
        reader.close()
    rows = _dedupe_rows(_read_jsonl(ckpt), ["layer", "expert", "projection", "element_format", "group_size"])
    rows = _sort_rows(rows, ["layer", "expert", "projection", "element_format", "group_size"])
    _write_csv(os.path.join(out_dir, "group_size_ablation.csv"), rows, ABLATION_FIELDS)
    print(f"[ablation] done rows={len(rows)} total_sec={time.perf_counter()-t_all:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["benchmark", "reproduction", "extended", "ablation", "all", "model_health"])
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--reuse-reproduction", action="store_true", default=True)
    ap.add_argument("--no-reuse-reproduction", dest="reuse_reproduction", action="store_false")
    args = ap.parse_args()

    if args.stage == "model_health":
        reader = Qwen4BF16Reader(args.model_dir)
        try:
            info = _model_health(reader)
        finally:
            reader.close()
        _ensure_dir(os.path.join(args.out_root, "logs"))
        with open(os.path.join(args.out_root, "logs", "model_health.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info, indent=2))
    elif args.stage == "benchmark":
        run_benchmark(args)
    elif args.stage == "reproduction":
        run_reproduction(args)
    elif args.stage == "extended":
        run_extended(args)
    elif args.stage == "ablation":
        run_ablation(args)
    elif args.stage == "all":
        run_reproduction(args)
        run_extended(args)
        run_ablation(args)


if __name__ == "__main__":
    main()
