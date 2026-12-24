"""Within-layer all-256-expert experiment for Issue #89 follow-up.

For all 40 layers, processes all 256 routed experts and all 3 projections for six
core methods. Uses multiprocessing across (layer, 32-expert block) chunks with
resumable per-chunk JSONL files, then aggregates to CSV.

Run in foreground small test:
  python src/run_within_layer.py --workers 2 --threads-per-worker 1 --max-chunks 1
Full run (recommended in background):
  python -u src/run_within_layer.py --workers 12 --threads-per-worker 1
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from typing import Dict, List, Tuple

import torch

from quantizers import get_method_spec, quantize_matrix
from weight_loader import Qwen4BF16Reader, MODEL_DIR_DEFAULT

ROOT_DEFAULT = "/data/experiments/issue89_weight_quant"
LAYERS = list(range(40))
EXPERTS = list(range(256))
PROJECTIONS = ["gate", "up", "down"]
METHOD_IDS = ["01", "05", "07", "09", "11", "12"]
CHUNK_SIZE = 32


def _chunk_path(out_dir: str, layer: int, chunk: int) -> str:
    return os.path.join(out_dir, "layers", f"layer_{layer:02d}_chunk_{chunk:02d}.jsonl")


def _read_chunk_done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(int(rec["expert"]))
            except Exception:
                continue
    return done


def process_chunk(task: Tuple[int, int, str, str, Tuple[str, ...], int]) -> Tuple[int, int, int, int, float]:
    layer, chunk, out_dir, model_dir, methods, threads = task
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    path = _chunk_path(out_dir, layer, chunk)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    experts = EXPERTS[chunk * CHUNK_SIZE:(chunk + 1) * CHUNK_SIZE]
    done = _read_chunk_done(path)
    remaining = [e for e in experts if e not in done]
    if not remaining:
        return (layer, chunk, len(done), 0, 0.0)
    reader = Qwen4BF16Reader(model_dir, verify_index=False)
    t0 = time.perf_counter()
    written = 0
    try:
        with open(path, "a", encoding="utf-8") as f:
            for expert in remaining:
                ex = reader.get_expert(layer, expert, with_hashes=False)
                errs: Dict[str, Dict[str, float]] = {}
                for projection in PROJECTIONS:
                    W = ex.get(projection)
                    W64 = W.to(torch.float64)
                    den = torch.linalg.vector_norm(W64)
                    den_v = float(den.item())
                    per_method = {}
                    for mid in methods:
                        out = quantize_matrix(W, mid)
                        diff = out["W_hat"].to(torch.float64) - W64
                        if den_v == 0.0:
                            val = 0.0
                        else:
                            val = 100.0 * float((torch.linalg.vector_norm(diff) / den).item())
                        per_method[mid] = val
                    errs[projection] = per_method
                rec = {"layer": layer, "expert": expert, "errors": errs}
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                written += 1
                done.add(expert)
                if (len(done) % 8) == 0:
                    print(f"[within] layer={layer:2d} chunk={chunk} expert={expert:3d} "
                          f"done_in_chunk={len(done)}/32 elapsed={time.perf_counter()-t0:.1f}s",
                          flush=True)
    finally:
        reader.close()
    return (layer, chunk, len(done), written, time.perf_counter() - t0)


def aggregate(out_dir: str) -> None:
    layers_dir = os.path.join(out_dir, "layers")
    files = sorted(f for f in os.listdir(layers_dir) if f.startswith("layer_") and f.endswith(".jsonl"))
    # map (layer, expert) -> record, dedupe keeping last
    recs = {}
    for fn in files:
        with open(os.path.join(layers_dir, fn), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    recs[(int(r["layer"]), int(r["expert"]))] = r
                except Exception:
                    continue
    print(f"[within] aggregate expert records={len(recs)} (expected {40*256})", flush=True)
    methods = METHOD_IDS
    specs = {m: get_method_spec(m) for m in methods}
    # Expert-level table (mean over 3 projections) and full matrix-method table
    expert_rows = []
    matrix_rows = []
    for (layer, expert) in sorted(recs):
        r = recs[(layer, expert)]
        errs = r["errors"]
        for mid in methods:
            spec = specs[mid]
            vals = {}
            for proj in PROJECTIONS:
                v = float(errs[proj][mid])
                vals[proj] = v
                matrix_rows.append({
                    "layer": layer, "expert": expert, "projection": proj,
                    "method_id": mid, "quant_method": spec.method,
                    "element_format": spec.element_format, "group_size": spec.group_size or "",
                    "scale_dtype": spec.scale_dtype, "search_method": spec.search_method,
                    "relative_l2_percent": v,
                })
            expert_rows.append({
                "layer": layer, "expert": expert, "method_id": mid,
                "quant_method": spec.method, "gate": vals["gate"], "up": vals["up"],
                "down": vals["down"],
                "expert_mean_relative_l2_percent": (vals["gate"] + vals["up"] + vals["down"]) / 3.0,
            })
    matrix_fields = ["layer", "expert", "projection", "method_id", "quant_method",
                     "element_format", "group_size", "scale_dtype", "search_method",
                     "relative_l2_percent"]
    tmp = os.path.join(out_dir, "within_layer_errors.csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=matrix_fields, extrasaction="ignore")
        w.writeheader()
        for row in matrix_rows:
            w.writerow(row)
    os.replace(tmp, os.path.join(out_dir, "within_layer_errors.csv"))

    expert_fields = ["layer", "expert", "method_id", "quant_method", "gate", "up", "down",
                     "expert_mean_relative_l2_percent"]
    tmp = os.path.join(out_dir, "within_layer_expert_errors.csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=expert_fields, extrasaction="ignore")
        w.writeheader()
        for row in expert_rows:
            w.writerow(row)
    os.replace(tmp, os.path.join(out_dir, "within_layer_expert_errors.csv"))
    print(f"[within] wrote within_layer_errors rows={len(matrix_rows)}, "
          f"within_layer_expert_errors rows={len(expert_rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--methods", default=",".join(METHOD_IDS))
    ap.add_argument("--layers", default="")
    ap.add_argument("--max-chunks", type=int, default=0, help="limit tasks for smoke test")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(args.out_root, "results", "within_layer")
    os.makedirs(os.path.join(out_dir, "layers"), exist_ok=True)
    if args.aggregate_only:
        aggregate(out_dir)
        return

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    for m in methods:
        get_method_spec(m)
    layers = LAYERS
    if args.layers:
        layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    tasks = []
    for layer in layers:
        for chunk in range(0, 256 // CHUNK_SIZE):
            tasks.append((layer, chunk, out_dir, args.model_dir, methods, args.threads_per_worker))
    if args.max_chunks and args.max_chunks > 0:
        tasks = tasks[:args.max_chunks]
    print(f"[within] tasks={len(tasks)} workers={args.workers} threads/worker={args.threads_per_worker} methods={methods}",
          flush=True)

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    completed = 0
    with ctx.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(process_chunk, tasks):
            layer, chunk, done, written, elapsed = result
            completed += 1
            print(f"[within] finished task layer={layer:2d} chunk={chunk} done={done}/32 written={written} "
                  f"task_sec={elapsed:.1f} overall={completed}/{len(tasks)} wall={time.perf_counter()-t0:.1f}s",
                  flush=True)
    aggregate(out_dir)


if __name__ == "__main__":
    main()
