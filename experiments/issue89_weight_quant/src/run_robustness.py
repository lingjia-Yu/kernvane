"""Data generation for Issue #89 follow-up robustness checks.

Stages:
  random_experts   - 8 new random experts x 40 layers x 3 projections, methods 07/09 + G32 stats
  group_size_sweep - complete G16/G32/G64/G128 E2M1/INT4 errors for the original 960 matrices
  all              - both stages
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from typing import Dict, List, Tuple

import torch

from metrics import reconstruction_metrics, weight_statistics
from quantizers import get_method_spec, quantize_ablation, quantize_matrix
from weight_loader import Qwen4BF16Reader, MODEL_DIR_DEFAULT

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"
PROJECTIONS = ["gate", "up", "down"]
EXT_LAYERS = list(range(40))
EXT_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]
ORIGINAL_EXPERTS = set(EXT_EXPERTS)
RANDOM_SEED = 20261224
N_RANDOM_EXPERTS = 8
RANDOM_METHOD_IDS = ["07", "09"]  # E2M1 G32 E4M3 five, Signed INT4 G32 E4M3 five
GROUP_SIZES = [16, 32, 64, 128]


def _setup(threads: int):
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _append_jsonl(path: str, rec: dict):
    _ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def _read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _write_csv(path: str, rows: List[dict], fields):
    _ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def _sample_random_experts() -> List[int]:
    pool = [e for e in range(256) if e not in ORIGINAL_EXPERTS]
    rng = random.Random(RANDOM_SEED)
    return sorted(rng.sample(pool, N_RANDOM_EXPERTS))


def _rel_l2_percent(W: torch.Tensor, W_hat: torch.Tensor) -> float:
    W64 = W.to(torch.float64)
    diff = W_hat.to(torch.float64) - W64
    den = torch.linalg.vector_norm(W64)
    if float(den.item()) == 0.0:
        return 0.0
    return 100.0 * float((torch.linalg.vector_norm(diff) / den).item())


def run_random_experts(args):
    _setup(args.threads)
    root = args.out_root
    out_dir = os.path.join(root, "results", "robustness")
    _ensure_dir(out_dir)
    experts = _sample_random_experts()
    with open(os.path.join(out_dir, "random_expert_set.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": RANDOM_SEED, "original_experts": EXT_EXPERTS,
            "sampled_experts": experts, "excluded_original": sorted(ORIGINAL_EXPERTS),
            "n": len(experts), "layers": "0..39", "projections": PROJECTIONS,
            "methods": RANDOM_METHOD_IDS,
        }, f, indent=2)
    res_ckpt = os.path.join(out_dir, "random_experts_results.jsonl")
    stat_ckpt = os.path.join(out_dir, "random_experts_stats.jsonl")
    done = {(int(r["layer"]), int(r["expert"]), r["projection"], r["method_id"])
            for r in _read_jsonl(res_ckpt)}
    stats_done = {(int(r["layer"]), int(r["expert"]), r["projection"])
                  for r in _read_jsonl(stat_ckpt)}
    reader = Qwen4BF16Reader(args.model_dir)
    t0 = time.perf_counter()
    try:
        for i, layer in enumerate(EXT_LAYERS):
            for expert in experts:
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
                        _append_jsonl(stat_ckpt, srow)
                        stats_done.add(skey)
                    for mid in RANDOM_METHOD_IDS:
                        key = (layer, expert, projection, mid)
                        if key in done:
                            continue
                        spec = get_method_spec(mid)
                        tt = time.perf_counter()
                        out = quantize_matrix(W, mid)
                        elapsed = time.perf_counter() - tt
                        m = reconstruction_metrics(W, out["W_hat"], out["method_spec"],
                                                   out["group_size"], elapsed_time=elapsed)
                        row = {
                            "layer": layer, "expert": expert, "projection": projection,
                            "weight_sha256": sha, "weight_dtype": "bfloat16",
                            "shape": f"{W.shape[0]}x{W.shape[1]}", "numel": int(W.numel()),
                            "method_id": mid, "quant_method": spec.method,
                            "element_format": spec.element_format,
                            "group_size": int(out["group_size"]),
                            "scale_dtype": spec.scale_dtype,
                            "search_method": spec.search_method,
                        }
                        for k in ["relative_l2_percent", "mse", "mae", "max_abs_error",
                                  "cosine_similarity", "theoretical_bits_per_weight",
                                  "theoretical_storage_bytes", "elapsed_time"]:
                            row[k] = m[k]
                        _append_jsonl(res_ckpt, row)
                        done.add(key)
            print(f"[random_experts] layer={layer:2d} done={len(done)}/1920 elapsed={time.perf_counter()-t0:.1f}s",
                  flush=True)
    finally:
        reader.close()
    rows = _read_jsonl(res_ckpt)
    # dedupe and sort
    dmap = {}
    for r in rows:
        dmap[(int(r["layer"]), int(r["expert"]), r["projection"], r["method_id"])] = r
    rows = sorted(dmap.values(), key=lambda r: (int(r["layer"]), int(r["expert"]), r["projection"], r["method_id"]))
    fields = ["layer", "expert", "projection", "weight_sha256", "weight_dtype", "shape", "numel",
              "method_id", "quant_method", "element_format", "group_size", "scale_dtype",
              "search_method", "relative_l2_percent", "mse", "mae", "max_abs_error",
              "cosine_similarity", "theoretical_bits_per_weight", "theoretical_storage_bytes",
              "elapsed_time"]
    _write_csv(os.path.join(out_dir, "random_experts_results.csv"), rows, fields)
    srows = _read_jsonl(stat_ckpt)
    smap = {}
    for r in srows:
        smap[(int(r["layer"]), int(r["expert"]), r["projection"])] = r
    srows = sorted(smap.values(), key=lambda r: (int(r["layer"]), int(r["expert"]), r["projection"]))
    if srows:
        _write_csv(os.path.join(out_dir, "random_experts_stats.csv"), srows, list(srows[0].keys()))
    print(f"[random_experts] done experts={experts} rows={len(rows)} stats={len(srows)}", flush=True)


def run_group_size_sweep(args):
    _setup(args.threads)
    root = args.out_root
    out_dir = os.path.join(root, "results", "robustness")
    _ensure_dir(out_dir)
    # Reuse existing extended results for G16/G32
    ext_rows = { }
    ext_path = os.path.join(root, "results", "extended", "extended_results.csv")
    with open(ext_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ext_rows[(int(r["layer"]), int(r["expert"]), r["projection"], r["method_id"])] = float(r["relative_l2_percent"])
    ckpt = os.path.join(out_dir, "group_size_sweep_960.jsonl")
    existing = {}
    for r in _read_jsonl(ckpt):
        existing[(int(r["layer"]), int(r["expert"]), r["projection"])] = r
    reader = Qwen4BF16Reader(args.model_dir)
    t0 = time.perf_counter()
    try:
        for layer in EXT_LAYERS:
            for expert in EXT_EXPERTS:
                ex = reader.get_expert(layer, expert, with_hashes=False)
                for projection in PROJECTIONS:
                    key = (layer, expert, projection)
                    if key in existing:
                        continue
                    W = ex.get(projection)
                    row = {"layer": layer, "expert": expert, "projection": projection,
                           "shape": f"{W.shape[0]}x{W.shape[1]}"}
                    # G16/G32 from extended methods 11/12 and 07/09
                    base = {
                        "e2m1_g16": ext_rows[(layer, expert, projection, "11")],
                        "e2m1_g32": ext_rows[(layer, expert, projection, "07")],
                        "int4_g16": ext_rows[(layer, expert, projection, "12")],
                        "int4_g32": ext_rows[(layer, expert, projection, "09")],
                    }
                    row.update(base)
                    for G in [64, 128]:
                        for fmt, prefix in [("e2m1", "e2m1"), ("int4_signed", "int4")]:
                            tt = time.perf_counter()
                            out = quantize_ablation(W, fmt, G)
                            elapsed = time.perf_counter() - tt
                            row[f"{prefix}_g{G}"] = _rel_l2_percent(W, out["W_hat"])
                            row[f"elapsed_{prefix}_g{G}"] = elapsed
                    _append_jsonl(ckpt, row)
                    existing[key] = row
            print(f"[group_size_sweep] layer={layer:2d} done={len(existing)}/960 elapsed={time.perf_counter()-t0:.1f}s",
                  flush=True)
    finally:
        reader.close()
    rows = sorted(existing.values(), key=lambda r: (int(r["layer"]), int(r["expert"]), r["projection"]))
    fields = ["layer", "expert", "projection", "shape",
              "e2m1_g16", "e2m1_g32", "e2m1_g64", "e2m1_g128",
              "int4_g16", "int4_g32", "int4_g64", "int4_g128",
              "elapsed_e2m1_g64", "elapsed_e2m1_g128", "elapsed_int4_g64", "elapsed_int4_g128"]
    _write_csv(os.path.join(out_dir, "group_size_sweep_960.csv"), rows, fields)
    print(f"[group_size_sweep] done rows={len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["random_experts", "group_size_sweep", "all"])
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    if args.stage in ("random_experts", "all"):
        run_random_experts(args)
    if args.stage in ("group_size_sweep", "all"):
        run_group_size_sweep(args)


if __name__ == "__main__":
    main()
