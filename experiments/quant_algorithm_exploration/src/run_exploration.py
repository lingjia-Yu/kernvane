"""Unified runner: fine-grained Mixed INT4/FP4, Adaptive Group Size, Outlier-aware INT4,
Sign-bit Reuse real pack/unpack, and fixed baselines.

Stages:
  validation  - 36 original matrices (full configs, pack/unpack + independent Python ref sample)
  main        - 960 matrices (all core configs, pack/unpack verification at base-block level)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import torch

OLD_SRC = "/data/experiments/issue89_weight_quant/src"
if OLD_SRC not in sys.path:
    sys.path.insert(0, OLD_SRC)

from weight_loader import Qwen4BF16Reader, MODEL_DIR_DEFAULT  # noqa: E402
import explore_core as ec  # noqa: E402
import sign_bit_codec as sbc  # noqa: E402

ROOT_DEFAULT = "/data/experiments/quant_algorithm_exploration"
PROJECTIONS = ["gate", "up", "down"]
VALIDATION_LAYERS = [0, 7, 14, 23, 32, 39]
VALIDATION_EXPERTS = [0, 137]
MAIN_LAYERS = list(range(40))
MAIN_EXPERTS = [0, 17, 42, 73, 101, 137, 189, 255]
GS = [16, 32, 64]
ADAPTIVE_UNITS = ["row", "chunk_256"]
ADAPTIVE_LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.5]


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


def _append_jsonl(path: str, rec: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def _write_csv(path: str, rows: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def _fixed_row(W, W_hat, layer, expert, projection, G, fmt, method):
    N, K = W.shape
    fw = {"fp4_weight_fraction": 1.0 if fmt == "e2m1" else 0.0,
          "fp4_unit_fraction": 1.0 if fmt == "e2m1" else 0.0,
          "fp4_block_fraction": 1.0 if fmt == "e2m1" else 0.0}
    row = ec.selection_metrics(W, W_hat, fw, N, K, G, "matrix",
                               method=method, scale_mode="standard",
                               scale_type="fixed")
    row.update({
        "layer": layer, "expert": expert, "projection": projection,
        "shape": f"{N}x{K}", "element_format": fmt,
        "selection_granularity": "fixed",
        "granularity_aliases": "fixed",
    })
    return row


def _adaptive_row(W, layer, expert, projection, fmt, block_results, unit, lam):
    out = ec.adapt_group_size(W, block_results, unit, lam)
    N, K = W.shape
    row = {
        "layer": layer, "expert": expert, "projection": projection,
        "shape": f"{N}x{K}", "element_format": fmt,
        "method": f"adaptive_group_size_{fmt}",
        "scale_mode": "independent",
        "group_size": "adaptive",
        "selection_granularity": unit,
        "granularity_aliases": unit,
        "relative_l2_percent": out["relative_l2_percent"],
        "fp4_weight_fraction": "", "fp4_unit_fraction": "", "fp4_block_fraction": "",
        "selection_units_per_matrix": out["units"],
        "lambda": lam,
        "data_bytes": (N * K) // 2,
        "block_scale_bytes": out["scale_bytes"],
        "matrix_scale_bytes": out["matrix_scale_bytes"],
        "format_metadata_bytes": out["group_tag_bytes"],
        "format_metadata_bits_per_weight": out["group_tag_bits_per_weight"],
        "total_metadata_bytes": out["total_metadata_bytes"],
        "total_storage_bytes": out["total_storage_bytes"],
        "theoretical_bits_per_weight": out["theoretical_bits_per_weight"],
        "scale_bits_per_weight": "",  # variable
        "matrix_scale_bits_per_matrix": 32,
        "format_tag_bits_per_matrix": 2 * out["units"],
        "sign_bit_tags_used_per_matrix": 0,
        "chosen_G16_fraction": out["chosen_G_fractions"].get(16, 0.0),
        "chosen_G32_fraction": out["chosen_G_fractions"].get(32, 0.0),
        "chosen_G64_fraction": out["chosen_G_fractions"].get(64, 0.0),
    }
    return row


def _oa_clip_row(W, layer, expert, projection, G):
    N, K = W.shape
    res = ec.quantize_int4_oa_clip(W, G)
    numel = N * K
    data_bytes = numel // 2
    scale_bytes = numel // G
    matrix_scale_bytes = 4
    meta = scale_bytes + matrix_scale_bytes
    total = data_bytes + meta
    row = {
        "layer": layer, "expert": expert, "projection": projection,
        "shape": f"{N}x{K}", "element_format": "int4_signed",
        "method": "outlier_aware_int4_clip",
        "scale_mode": "standard", "group_size": G,
        "selection_granularity": "fixed", "granularity_aliases": "fixed",
        "relative_l2_percent": ec.relative_l2_percent(W, res["hat"]),
        "fp4_weight_fraction": 0.0, "fp4_unit_fraction": 0.0, "fp4_block_fraction": 0.0,
        "selection_units_per_matrix": 0,
        "data_bytes": data_bytes, "block_scale_bytes": scale_bytes,
        "matrix_scale_bytes": matrix_scale_bytes,
        "format_metadata_bytes": 0, "format_metadata_bits_per_weight": 0.0,
        "total_metadata_bytes": meta, "total_storage_bytes": total,
        "theoretical_bits_per_weight": total * 8.0 / numel,
        "scale_bits_per_weight": 8.0 / G,
        "matrix_scale_bits_per_matrix": 32, "format_tag_bits_per_matrix": 0,
        "sign_bit_tags_used_per_matrix": 0,
        "clip_candidate_count": len(ec.CLIP_CANDIDATES),
    }
    return row


def _oa_sparse_row(W, layer, expert, projection, G, k):
    N, K = W.shape
    res = ec.quantize_int4_oa_sparse(W, G=G, k=k)
    row = {
        "layer": layer, "expert": expert, "projection": projection,
        "shape": f"{N}x{K}", "element_format": "int4_signed",
        "method": f"outlier_aware_int4_sparse_k{k}",
        "scale_mode": "standard", "group_size": G,
        "selection_granularity": "fixed", "granularity_aliases": "fixed",
        "relative_l2_percent": res["relative_l2_percent"],
        "fp4_weight_fraction": 0.0, "fp4_unit_fraction": 0.0, "fp4_block_fraction": 0.0,
        "selection_units_per_matrix": 0,
        "data_bytes": res["data_bytes"],
        "block_scale_bytes": res["block_scale_bytes"],
        "matrix_scale_bytes": res["matrix_scale_bytes"],
        "format_metadata_bytes": res["outlier_metadata_bytes"],
        "format_metadata_bits_per_weight": res["outlier_bits_per_block"] / G,
        "total_metadata_bytes": res["total_metadata_bytes"],
        "total_storage_bytes": res["total_storage_bytes"],
        "theoretical_bits_per_weight": res["theoretical_bits_per_weight"],
        "scale_bits_per_weight": 8.0 / G,
        "matrix_scale_bits_per_matrix": 32, "format_tag_bits_per_matrix": 0,
        "sign_bit_tags_used_per_matrix": 0,
        "outlier_k": k, "outlier_bits_per_block": res["outlier_bits_per_block"],
        "outlier_index_bits": res["outlier_index_bits"],
        "outlier_metadata_bytes": res["outlier_metadata_bytes"],
    }
    return row


def process_expert(task):
    layer, expert, config = task
    stage = config["stage"]
    model_dir = config["model_dir"]
    chunk_dir = config["chunk_dir"]
    verify_all = config.get("verify_all", False)
    verify_py_ref = config.get("verify_python_ref", False)
    sparse_all_g = config.get("sparse_all_g", False)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    out_path = os.path.join(chunk_dir, f"layer_{layer:02d}_expert_{expert:03d}.jsonl")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return (layer, expert, 0, 0.0, "skipped")
    tmp_path = out_path + ".tmp"
    reader = Qwen4BF16Reader(model_dir, verify_index=False)
    t0 = time.perf_counter()
    n_rows = 0
    n_blocks = 0
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            ex = reader.get_expert(layer, expert, with_hashes=False)
            for projection in PROJECTIONS:
                W = ex.get(projection)
                N, K = W.shape
                g_i, g_f = ec.matrix_scales(W, "independent")
                g_shared = g_f
                fp4_res = {}
                int4_ind = {}
                int4_shared = {}
                for G in GS:
                    fp4_res[G] = ec.quantize_blocks(W, "e2m1", G, g_f)
                    int4_ind[G] = ec.quantize_blocks(W, "int4_signed", G, g_i)
                    if float(g_shared.item()) == float(g_i.item()):
                        int4_shared[G] = int4_ind[G]
                    else:
                        int4_shared[G] = ec.quantize_blocks(W, "int4_signed", G, g_shared)
                rows = []

                # Fixed baselines
                for G in GS:
                    rows.append(_fixed_row(W, int4_ind[G]["hat"], layer, expert, projection,
                                           G, "int4_signed", "fixed_int4"))
                    rows.append(_fixed_row(W, fp4_res[G]["hat"], layer, expert, projection,
                                           G, "e2m1", "fixed_fp4"))

                # Ordinary mixed format (independent and shared matrix scale)
                for mode, int4_store in [("independent", int4_ind), ("shared", int4_shared)]:
                    for G in GS:
                        for sp in ec.valid_granularities(N, K, G):
                            gran = sp["name"]
                            mask, info = ec.choose_format_per_unit(
                                int4_store[G]["block_sse"], fp4_res[G]["block_sse"],
                                N, K, G, gran)
                            W_hat = ec.compose_mixed_hat(int4_store[G]["hat"], fp4_res[G]["hat"], mask)
                            fw = {
                                "fp4_weight_fraction": float(mask.float().mean().item()),
                                "fp4_unit_fraction": info["unit_fp4_fraction"],
                                "fp4_block_fraction": float(mask.float().mean().item()),
                            }
                            row = ec.selection_metrics(
                                W, W_hat, fw, N, K, G, gran,
                                method=f"ordinary_mixed_{mode}", scale_mode=mode,
                                scale_type="mixed")
                            row.update({
                                "layer": layer, "expert": expert, "projection": projection,
                                "shape": f"{N}x{K}", "element_format": "mixed",
                                "fp4_unit_count": info["unit_fp4_count"],
                                "selection_unit_count": info["units"],
                                "fp4_block_count": int(mask.sum().item()),
                                "total_blocks": info["blocks_total"],
                            })
                            rows.append(row)

                # Sign-bit Reuse mixed (real CPU pack/unpack validation)
                for G in GS:
                    for sp in ec.valid_granularities(N, K, G):
                        gran = sp["name"]
                        mask, info = ec.choose_format_per_unit(
                            int4_ind[G]["block_sse"], fp4_res[G]["block_sse"], N, K, G, gran)
                        W_hat = ec.compose_mixed_hat(int4_ind[G]["hat"], fp4_res[G]["hat"], mask)
                        fw = {
                            "fp4_weight_fraction": float(mask.float().mean().item()),
                            "fp4_unit_fraction": info["unit_fp4_fraction"],
                            "fp4_block_fraction": float(mask.float().mean().item()),
                        }
                        row = ec.selection_metrics(
                            W, W_hat, fw, N, K, G, gran,
                            method="sign_bit_reuse_mixed", scale_mode="amax_derived",
                            scale_type="sign_bit_reuse")
                        row.update({
                            "layer": layer, "expert": expert, "projection": projection,
                            "shape": f"{N}x{K}", "element_format": "mixed",
                            "fp4_unit_count": info["unit_fp4_count"],
                            "selection_unit_count": info["units"],
                            "fp4_block_count": int(mask.sum().item()),
                            "total_blocks": info["blocks_total"],
                            "pack_bytes_per_block": G // 2 + 1,
                            "amax_fp32_header_bytes": 4,
                        })
                        verify_this = verify_all or verify_py_ref or (sp["blocks_per_unit"] == 1)
                        if verify_this:
                            packed = sbc.pack_mixed_from_block_results(
                                int4_ind[G], fp4_res[G], mask, G)
                            if int(packed.shape[-1]) != G // 2 + 1:
                                raise RuntimeError("packed block size mismatch")
                            amax = float(W.abs().max().item())
                            raw_amax = sbc.pack_amax_fp32(amax)
                            if len(raw_amax) != 4:
                                raise RuntimeError("amax header size mismatch")
                            amax2 = sbc.unpack_amax_fp32(raw_amax)
                            W_dec = sbc.reconstruct_from_packed(packed, G, amax2)
                            diff = float((W_dec - W_hat).abs().max().item())
                            row["pack_unpack_max_abs_diff"] = diff
                            row["pack_unpack_match"] = diff <= 1e-6
                            row["pack_unpack_verified_scope"] = (
                                "all_configs" if (verify_all or verify_py_ref) else "base_block_sample")
                            if verify_py_ref:
                                blk0 = bytes(int(x) for x in packed[0, 0].tolist())
                                ref = sbc.unpack_reference_python([[blk0]], G, amax2)[0]
                                ref_t = torch.tensor(ref, dtype=torch.float32)
                                py_diff = float((ref_t - W_dec[0, :G]).abs().max().item())
                                row["python_ref_max_abs_diff"] = py_diff
                                row["python_ref_match"] = py_diff <= 1e-5
                        rows.append(row)

                # Adaptive group size (INT4 and FP4 independently)
                for fmt, bres in [("int4_signed", int4_ind), ("e2m1", fp4_res)]:
                    for unit in ADAPTIVE_UNITS:
                        for lam in ADAPTIVE_LAMBDAS:
                            rows.append(_adaptive_row(W, layer, expert, projection,
                                                      fmt, bres, unit, lam))

                # Outlier-aware INT4
                for G in GS:
                    rows.append(_oa_clip_row(W, layer, expert, projection, G))
                sparse_gs = GS if sparse_all_g else [32]
                for G in sparse_gs:
                    for k in [1, 2]:
                        rows.append(_oa_sparse_row(W, layer, expert, projection, G, k))

                # Block-level distribution stats for independent block-level mixed
                for G in GS:
                    st = ec.block_feature_and_gain(
                        W, G, int4_ind[G]["block_sse"], fp4_res[G]["block_sse"])
                    brow = {
                        "kind": "block_stat", "layer": layer, "expert": expert,
                        "projection": projection, "shape": f"{N}x{K}",
                        "group_size": G, **st,
                    }
                    f.write(json.dumps({"kind": "block_stat", "row": brow},
                                       ensure_ascii=False, allow_nan=True) + "\n")
                    n_blocks += 1
                for row in rows:
                    f.write(json.dumps({"kind": "result", "row": row},
                                       ensure_ascii=False, allow_nan=True) + "\n")
                    n_rows += 1
        os.replace(tmp_path, out_path)
    finally:
        reader.close()
    return (layer, expert, n_rows, time.perf_counter() - t0, "done")


def run_stage(args):
    root = args.out_root
    if args.stage == "validation":
        layers, experts = VALIDATION_LAYERS, VALIDATION_EXPERTS
        out_dir = os.path.join(root, "results", "validation_36")
        verify_all, verify_py, sparse_all = True, True, True
    else:
        layers, experts = MAIN_LAYERS, MAIN_EXPERTS
        out_dir = os.path.join(root, "results", "main_960")
        verify_all, verify_py, sparse_all = False, False, False
    chunk_dir = os.path.join(out_dir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    config = {
        "stage": args.stage, "model_dir": args.model_dir, "chunk_dir": chunk_dir,
        "verify_all": verify_all, "verify_python_ref": verify_py, "sparse_all_g": sparse_all,
    }
    tasks = [(layer, expert, config) for layer in layers for expert in experts]
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    print(f"[explore] stage={args.stage} tasks={len(tasks)} workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for layer, expert, n_rows, elapsed, status in pool.imap_unordered(process_expert, tasks):
            done += 1
            print(f"[explore] task layer={layer:2d} expert={expert:3d} status={status} "
                  f"rows={n_rows} task_sec={elapsed:.1f} overall={done}/{len(tasks)} "
                  f"wall={time.perf_counter()-t0:.1f}s", flush=True)
    # aggregate
    rows = []
    brows = []
    for fn in sorted(os.listdir(chunk_dir)):
        if not fn.endswith(".jsonl"):
            continue
        for rec in _read_jsonl(os.path.join(chunk_dir, fn)):
            if rec.get("kind") == "result":
                rows.append(rec["row"])
            elif rec.get("kind") == "block_stat":
                brows.append(rec["row"])

    def _sort_key(r):
        return (int(r["layer"]), int(r["expert"]), str(r["projection"]), str(r.get("method", "")),
                str(r.get("scale_mode", "")), str(r.get("group_size", "")),
                str(r.get("selection_granularity", "")), str(r.get("lambda", "")),
                str(r.get("element_format", "")))

    rows = sorted(rows, key=_sort_key)
    brows = sorted(brows, key=lambda r: (int(r["layer"]), int(r["expert"]), r["projection"], int(r["group_size"])))
    _write_csv(os.path.join(out_dir, "exploration_results.csv"), rows)
    _write_csv(os.path.join(out_dir, "block_level_stats.csv"), brows)
    print(f"[explore] stage={args.stage} done result_rows={len(rows)} block_rows={len(brows)} "
          f"wall={time.perf_counter()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["validation", "main"])
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()
    run_stage(args)


if __name__ == "__main__":
    main()
