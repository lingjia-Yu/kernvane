"""Core algorithms for fine-grained mixed INT4/FP4, adaptive group size, and outlier-aware INT4.

New independent experiment for Issue #89 follow-up exploration.
All quantizers operate on float32 W [N, K], contiguous groups along K within each row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

torch.set_grad_enabled(False)

FIVE_CANDIDATES = (1.0, 0.9375, 0.875, 0.8125, 0.75)
GROUP_SIZES = (16, 32, 64)
# Extended outlier-aware clipping search grid (r <= 1, finer and lower clipping range)
CLIP_CANDIDATES = tuple(1.0 - 0.0625 * i for i in range(13))  # 1.0 .. 0.25

# E2M1 rounding thresholds and magnitude table (same as Issue #89 validated codec)
_E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
_E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_TIE_UP = torch.tensor([0.75, 1.75, 3.5], dtype=torch.float32)


def _e4m3_positive_table() -> torch.Tensor:
    vals = []
    for code in range(128):
        if code == 127:
            vals.append(float("nan"))
            continue
        e = code >> 3
        m = code & 7
        if e == 0:
            v = m * (2.0 ** -9)
        else:
            v = (8 + m) * (2.0 ** (e - 10))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32)


E4M3_TABLE = _e4m3_positive_table()


def e2m1_round_code(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (rounded float32 values, uint8 codes) for FP4 E2M1.

    Code = (sign_bit << 3) | magnitude_code; tie to even magnitude code; saturate >6.
    Negative zero preserves sign bit via torch.signbit.
    """
    a = x.abs()
    idx = torch.bucketize(a, _E2M1_BOUNDS, right=False)
    idx = idx + ((a == 0.75) | (a == 1.75) | (a == 3.5)).to(idx.dtype)
    mag = _E2M1_TABLE[idx]
    sign = torch.signbit(x)
    vals = torch.where(sign, -mag, mag)
    codes = (idx.to(torch.uint8) | (sign.to(torch.uint8) << 3))
    return vals, codes


def e2m1_decode_codes(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.long)
    mag = _E2M1_TABLE[c & 7]
    sign = ((c >> 3) & 1).bool()
    return torch.where(sign, -mag, mag)


def e4m3fn_round_code(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Round non-negative fp32 to actual E4M3FN value and raw uint8 code (0..126)."""
    if not hasattr(torch, "float8_e4m3fn"):
        # software fallback via codebook searchsorted (ties to even code)
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        a = x.to(torch.float32)
        vals = E4M3_TABLE[:127]
        idx_right = torch.searchsorted(vals, a, right=True).clamp(1, vals.numel() - 1)
        idx_left = idx_right - 1
        lv, rv = vals[idx_left], vals[idx_right]
        ld = a - lv
        rd = rv - a
        choose_left = torch.where(ld == rd, (idx_left % 2) == 0, ld < rd)
        above = a >= vals[-1]
        idx = torch.where(above, torch.full_like(idx_left, 126),
                          torch.where(choose_left, idx_left, idx_right))
        val = vals[idx]
        return val, idx.to(torch.uint8)
    y = x.to(torch.float32).to(torch.float8_e4m3fn)
    code = y.view(torch.uint8)
    val = y.to(torch.float32)
    # valid non-negative scale codes must have sign bit 0 and not be NaN code 127
    bad = (code & 0x80) != 0
    if bool(bad.any().item()):
        # normalize -0.0 to +0 code; other negative scales are invalid for scale use
        if bool((~torch.isfinite(val[bad])).any().item()):
            raise ValueError("E4M3 scale rounding produced non-finite/negative scale")
        # only allow negative zero -> +0
        if bool((val[bad] != 0).any().item()):
            raise ValueError("E4M3 scale must be non-negative")
        code = torch.where(bad, torch.zeros_like(code), code)
    if bool((code == 127).any().item()):
        raise ValueError("E4M3 scale rounding produced NaN code 127")
    return val, code


def e4m3fn_decode_codes(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.long) & 0x7F
    if bool((c == 127).any().item()):
        raise ValueError("NaN E4M3 code 127 encountered")
    return E4M3_TABLE[c]


def _check_finite(W: torch.Tensor) -> None:
    if not torch.isfinite(W).all():
        raise ValueError("weight matrix contains NaN/Inf")


def _ensure_f32(W: torch.Tensor) -> torch.Tensor:
    if not isinstance(W, torch.Tensor):
        W = torch.as_tensor(W)
    W = W.to(torch.float32)
    _check_finite(W)
    if W.ndim != 2:
        raise ValueError("W must be 2D [N,K]")
    return W


def _format_qmax(fmt: str) -> float:
    if fmt == "e2m1":
        return 6.0
    if fmt == "int4_signed":
        return 7.0
    raise ValueError(f"unknown format {fmt}")


def _quantize_elements(x: torch.Tensor, fmt: str, return_codes: bool = True):
    if fmt == "e2m1":
        return e2m1_round_code(x)
    if fmt == "int4_signed":
        q = torch.clamp(torch.round(x), -8.0, 7.0)
        # two's complement 4-bit code: -8..-1 -> 8..15, 0..7 -> 0..7
        code = torch.remainder(q.to(torch.int64), 16).to(torch.uint8)
        return q, code
    raise ValueError(fmt)


def quantize_blocks(W: torch.Tensor, fmt: str, G: int, g: torch.Tensor,
                    candidates: Sequence[float] = FIVE_CANDIDATES) -> Dict[str, torch.Tensor]:
    """Block-wise E4M3 scale + five-candidate search for one element format.

    Matrix-level g is provided (FP32 scalar tensor). Returns:
      hat [N,K] float32 (QDQ reconstruction)
      block_sse [N, K/G] float32
      scale_codes [N, K/G] uint8 (0..126, non-negative E4M3FN code)
      weight_codes [N, K/G, G] uint8 (4-bit codes in low nibble)
      chosen_r_idx [N, K/G] uint8
    """
    W = _ensure_f32(W)
    N, K = W.shape
    if K % G != 0:
        raise ValueError(f"K={K} not divisible by G={G}")
    ng = K // G
    Wg = W.reshape(N, ng, G)
    amax_b = Wg.abs().amax(dim=-1, keepdim=True)
    qmax = _format_qmax(fmt)
    denom = g * qmax
    if not torch.isfinite(denom) or float(denom.item()) <= 0.0:
        # zero matrix handled naturally; otherwise invalid scale
        if float(W.abs().max().item()) == 0.0:
            z = torch.zeros_like(W)
            return {
                "hat": z,
                "block_sse": torch.zeros((N, ng), dtype=torch.float32),
                "scale_codes": torch.zeros((N, ng), dtype=torch.uint8),
                "weight_codes": torch.zeros((N, ng, G), dtype=torch.uint8),
                "chosen_r_idx": torch.zeros((N, ng), dtype=torch.uint8),
            }
        raise ValueError(f"invalid matrix scale denominator {denom.item()}")

    best_hat = None
    best_sse = None
    best_scale_code = None
    best_codes = None
    best_idx = torch.zeros((N, ng), dtype=torch.uint8)
    for ci, r in enumerate(candidates):
        ratio = (r * amax_b) / denom
        e4_val, e4_code = e4m3fn_round_code(ratio)
        scale = g * e4_val
        nonzero = scale > 0
        safe = torch.where(nonzero, scale, torch.ones_like(scale))
        scaled = Wg / safe
        qval, qcode = _quantize_elements(scaled, fmt)
        qval = torch.where(nonzero, qval, torch.zeros_like(qval))
        qcode = torch.where(nonzero, qcode, torch.zeros_like(qcode))
        hat = qval * scale
        sse = (hat - Wg).pow(2).sum(dim=-1).to(torch.float32)  # [N, ng]
        if best_hat is None:
            best_hat, best_sse = hat, sse
            best_scale_code = e4_code.squeeze(-1)
            best_codes = qcode
        else:
            better = sse < best_sse
            bm = better.unsqueeze(-1)
            best_hat = torch.where(bm, hat, best_hat)
            best_sse = torch.where(better, sse, best_sse)
            best_scale_code = torch.where(better, e4_code.squeeze(-1).to(torch.uint8), best_scale_code)
            best_codes = torch.where(bm, qcode, best_codes)
            best_idx = torch.where(better, torch.full_like(best_idx, ci), best_idx)
    return {
        "hat": best_hat.reshape(N, K),
        "block_sse": best_sse.to(torch.float32),
        "scale_codes": best_scale_code.to(torch.uint8),
        "weight_codes": best_codes.to(torch.uint8),
        "chosen_r_idx": best_idx,
    }


def matrix_scales(W: torch.Tensor, scale_mode: str = "independent") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (g_int4, g_fp4) scalars.

    independent: g_fmt = amax / (448 * qmax_fmt)
    shared:      g_common = amax / (448 * 6) used for both formats (safe for FP4)
    """
    W = _ensure_f32(W)
    amax = W.abs().max()
    if float(amax.item()) == 0.0:
        return torch.zeros_like(amax), torch.zeros_like(amax)
    g_fp4 = amax / (448.0 * 6.0)
    if scale_mode == "independent":
        g_int4 = amax / (448.0 * 7.0)
    elif scale_mode == "shared":
        g_int4 = g_fp4
    else:
        raise ValueError(scale_mode)
    return g_int4, g_fp4


# ---------------------------------------------------------------------------
# Selection granularities
# ---------------------------------------------------------------------------
GRANULARITY_ORDER = ["matrix", "row", "chunk_512", "chunk_256", "chunk_128", "chunk_64", "base_block"]


def valid_granularities(N: int, K: int, G: int) -> List[dict]:
    """Return deduplicated selection granularity specs for a matrix shape.

    Each spec: name, kind ('matrix'|'row'|'chunk'|'base_block'), unit_size
    weights per unit, units_per_row, units_per_matrix, blocks_per_unit.
    Deduplication is by actual partition:
      - row is identical to chunk_K when K==512 (down projection)
      - base_block is identical to chunk_64 when G==64
    For duplicate configurations the canonical preference is:
      row over chunk_K, chunk_64 over base_block (aliases recorded).
    """
    specs: List[dict] = []
    by_key: Dict[tuple, dict] = {}

    def ensure(label: str, kind: str, S: Optional[int], aliases=None):
        if S is None:
            key = ("matrix",)
        else:
            key = ("rowpart", int(S))
        if key in by_key:
            sp = by_key[key]
            al = set(sp.get("aliases", [sp["name"]]))
            al.add(label)
            if aliases:
                al.update(aliases)
            sp["aliases"] = sorted(al)
            return sp
        sp = {
            "name": label, "kind": kind, "unit_size": S,
            "aliases": sorted(set([label] + (aliases or []))),
        }
        by_key[key] = sp
        specs.append(sp)
        return sp

    ensure("matrix", "matrix", None)
    # row partition has unit size K
    ensure("row", "row", K)
    for S in [512, 256, 128, 64]:
        if S < G or K % S != 0 or S % G != 0:
            continue
        if S == K:
            ensure("row", "row", K, aliases=[f"chunk_{S}"])
        else:
            ensure(f"chunk_{S}", "chunk", S)
    # base block partition has unit size G
    if G == 64 and ("rowpart", 64) in by_key:
        ensure("chunk_64", "chunk", 64, aliases=["base_block"])
    else:
        ensure("base_block", "base_block", G)

    for sp in specs:
        kind = sp["kind"]
        if kind == "matrix":
            sp["units_per_row"] = 1
            sp["units_per_matrix"] = 1
            sp["unit_weight_count"] = N * K
            sp["blocks_per_unit"] = (N * K) // G
        else:
            S = int(sp["unit_size"])
            sp["unit_weight_count"] = S
            sp["units_per_row"] = K // S
            sp["units_per_matrix"] = N * (K // S)
            sp["blocks_per_unit"] = S // G
    return specs


def selection_layout(N: int, K: int, G: int, granularity: str) -> dict:
    specs = valid_granularities(N, K, G)
    for sp in specs:
        if sp["name"] == granularity or granularity in sp.get("aliases", []):
            return sp
    raise ValueError(f"invalid granularity {granularity} for shape {N}x{K}, G={G}; "
                     f"valid: {[s['name'] for s in specs]}")


def choose_format_per_unit(sse_int4: torch.Tensor, sse_fp4: torch.Tensor,
                           N: int, K: int, G: int, granularity: str) -> Tuple[torch.Tensor, dict]:
    """Return block-level fp4 mask [N, K/G] bool and selection info.

    Tie chooses INT4 (format_tag=0).
    """
    sp = selection_layout(N, K, G, granularity)
    ng = K // G
    kind = sp["kind"]
    if kind == "matrix":
        sum_i = sse_int4.sum()
        sum_f = sse_fp4.sum()
        fp4 = bool((sum_f < sum_i).item())
        mask = torch.full((N, ng), fp4, dtype=torch.bool)
        unit_fp4_count = int(fp4)
        units = 1
    elif kind == "row":
        sum_i = sse_int4.sum(dim=1)
        sum_f = sse_fp4.sum(dim=1)
        choose = sum_f < sum_i  # [N]
        mask = choose[:, None].expand(N, ng)
        unit_fp4_count = int(choose.sum().item())
        units = N
    else:
        B = sp["blocks_per_unit"]
        U = sp["units_per_row"]
        si = sse_int4.reshape(N, U, B).sum(dim=-1)
        sf = sse_fp4.reshape(N, U, B).sum(dim=-1)
        choose = sf < si  # [N, U]
        mask = choose.unsqueeze(-1).expand(N, U, B).reshape(N, ng)
        unit_fp4_count = int(choose.sum().item())
        units = N * U
    info = {
        "units": units,
        "unit_fp4_count": unit_fp4_count,
        "unit_fp4_fraction": unit_fp4_count / units if units else 0.0,
        "blocks_total": N * ng,
    }
    return mask, info


def compose_mixed_hat(hat_int4: torch.Tensor, hat_fp4: torch.Tensor, fp4_mask: torch.Tensor) -> torch.Tensor:
    N, K = hat_int4.shape
    G = K // fp4_mask.shape[1]
    m = fp4_mask.unsqueeze(-1).expand(-1, -1, G).reshape(N, K)
    return torch.where(m, hat_fp4, hat_int4)


def relative_l2_percent(W: torch.Tensor, W_hat: torch.Tensor) -> float:
    W64 = W.to(torch.float64)
    diff = W_hat.to(torch.float64) - W64
    den = torch.linalg.vector_norm(W64)
    if float(den.item()) == 0.0:
        return 0.0
    return 100.0 * float((torch.linalg.vector_norm(diff) / den).item())


def selection_metrics(W: torch.Tensor, W_hat: torch.Tensor, fmt_weights: dict,
                      N: int, K: int, G: int, granularity: str,
                      method: str, scale_mode: str, scale_type: str,
                      extra_metadata: Optional[dict] = None) -> Dict[str, object]:
    """Assemble per-matrix result row including theoretical storage accounting."""
    numel = N * K
    sp = selection_layout(N, K, G, granularity)
    units = sp["units_per_matrix"]
    if scale_type == "fixed":
        format_tag_bits = 0
        matrix_scale_bits = 32
        blocks_for_tag = 0
    elif scale_type == "mixed":
        format_tag_bits = units * 1
        if scale_mode == "independent" and granularity != "matrix":
            matrix_scale_bits = 64  # two FP32 scales (g_int4, g_fp4) per mixed matrix
        else:
            matrix_scale_bits = 32
        blocks_for_tag = 0
    elif scale_type == "sign_bit_reuse":
        format_tag_bits = 0  # format tag is bit7 of the existing 8-bit block scale
        matrix_scale_bits = 32  # one FP32 matrix amax, format scale recovered via tag/qmax
        blocks_for_tag = numel // G
    else:
        raise ValueError(scale_type)

    data_bytes = numel * 4 // 8
    scale_bytes = (numel // G) * 1
    matrix_scale_bytes = matrix_scale_bits // 8
    format_tag_bytes = math.ceil(format_tag_bits / 8) if format_tag_bits > 0 else 0
    metadata_bytes = scale_bytes + matrix_scale_bytes + format_tag_bytes
    total_bytes = data_bytes + metadata_bytes
    bits_per_weight = total_bytes * 8.0 / numel
    out = {
        "method": method,
        "scale_mode": scale_mode,
        "group_size": G,
        "selection_granularity": granularity,
        "granularity_aliases": "|".join(sp.get("aliases", [granularity])),
        "selection_units_per_matrix": units,
        "relative_l2_percent": relative_l2_percent(W, W_hat),
        "fp4_weight_fraction": fmt_weights.get("fp4_weight_fraction", 0.0),
        "fp4_unit_fraction": fmt_weights.get("fp4_unit_fraction", 0.0),
        "fp4_block_fraction": fmt_weights.get("fp4_block_fraction", 0.0),
        "data_bytes": data_bytes,
        "block_scale_bytes": scale_bytes,
        "matrix_scale_bytes": matrix_scale_bytes,
        "format_metadata_bytes": format_tag_bytes,
        "format_metadata_bits_per_weight": format_tag_bits / numel,
        "total_metadata_bytes": metadata_bytes,
        "total_storage_bytes": total_bytes,
        "theoretical_bits_per_weight": bits_per_weight,
        "scale_bits_per_weight": 8.0 / G,
        "matrix_scale_bits_per_matrix": matrix_scale_bits,
        "format_tag_bits_per_matrix": format_tag_bits,
        "sign_bit_tags_used_per_matrix": blocks_for_tag,
    }
    if extra_metadata:
        out.update(extra_metadata)
    return out


# ---------------------------------------------------------------------------
# Adaptive group size
# ---------------------------------------------------------------------------
def adaptive_unit_sse(sse_by_g: Dict[int, torch.Tensor], W: torch.Tensor,
                      unit_granularity: str) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, dict]:
    """Aggregate block SSE and element energy per selection unit for each G."""
    N, K = W.shape
    Gmax = max(sse_by_g)
    sp = selection_layout(N, K, Gmax, unit_granularity)
    kind = sp["kind"]
    if kind == "matrix":
        units_shape = (1,)
        energy = (W.to(torch.float64).pow(2)).sum().reshape(1)
    elif kind == "row":
        units_shape = (N,)
        energy = (W.to(torch.float64).pow(2)).sum(dim=1)
    else:
        S = sp["unit_size"]
        U = K // S
        units_shape = (N, U)
        energy = (W.to(torch.float64).pow(2)).reshape(N, U, S).sum(dim=-1)
    out_sse = {}
    for G, sse in sse_by_g.items():
        # sse shape [N, K/G]; need aggregate to the same units
        if kind == "matrix":
            out_sse[G] = sse.sum().reshape(1)
        elif kind == "row":
            out_sse[G] = sse.sum(dim=1)
        else:
            S = sp["unit_size"]
            if S < G or S % G != 0:
                raise ValueError(f"unit size {S} not compatible with G={G}")
            # number of G-blocks per unit = S/G; unit blocks along K = K/S
            # Convert to element interval sums via reshaping blocks per unit
            b_per_unit = S // G
            # K/G blocks per row -> reshape [N, K/S, b_per_unit]? only if S aligned
            # K/S * (S/G) = K/G
            out_sse[G] = sse.reshape(N, K // S, b_per_unit).sum(dim=-1)
    return out_sse, energy, sp


def adapt_group_size(W: torch.Tensor, block_results: Dict[int, dict],
                     unit_granularity: str, lam: float) -> Dict[str, object]:
    """Adaptive group size using cost = unit_relative_l2 + lam * (8/G).

    Smaller G reduces error but increases block-scale bits/weight (8/G).
    Choices are taken per selection unit from G in 16/32/64.
    """
    N, K = W.shape
    Gs = sorted(block_results)
    sse_by_g = {G: block_results[G]["block_sse"] for G in Gs}
    unit_sse, energy, sp = adaptive_unit_sse(sse_by_g, W, unit_granularity)
    shape = unit_sse[Gs[0]].shape
    costs = []
    rel_errs = []
    for G in Gs:
        err = torch.sqrt(unit_sse[G] / torch.clamp(energy, min=1e-30))
        cost = err + lam * (8.0 / G)
        costs.append(cost)
        rel_errs.append(err)
    cost_stack = torch.stack(costs, dim=0)  # [nG, *shape]
    # deterministic tie break: prefer larger G (less metadata)
    best_idx = torch.full(shape, len(Gs) - 1, dtype=torch.long)
    best_cost = cost_stack[-1].clone()
    for gi in range(len(Gs) - 2, -1, -1):
        better = cost_stack[gi] < best_cost
        best_cost = torch.where(better, cost_stack[gi], best_cost)
        best_idx = torch.where(better, torch.full_like(best_idx, gi), best_idx)
    # Compose W_hat from selected G per unit
    hats_flat = {G: block_results[G]["hat"] for G in Gs}
    if sp["kind"] == "matrix":
        gi = int(best_idx.reshape(-1)[0].item())
        W_hat = hats_flat[Gs[gi]]
        blocks_used = {"blocks_total": N * K // Gs[gi], "scale_bytes": N * K // Gs[gi]}
        chosen_counts = {G: (1 if G == Gs[gi] else 0) for G in Gs}
        units = 1
        used_G = Gs[gi]
    else:
        W_hat = torch.zeros_like(W)
        if sp["kind"] == "row":
            # best_idx [N]
            for gi, G in enumerate(Gs):
                row_mask = (best_idx == gi)
                if row_mask.any():
                    W_hat = torch.where(row_mask[:, None], hats_flat[G], W_hat)
        else:
            S = sp["unit_size"]
            U = K // S
            # best_idx [N,U]
            for gi, G in enumerate(Gs):
                unit_mask = (best_idx == gi)  # [N,U]
                if unit_mask.any():
                    elem_mask = unit_mask.unsqueeze(-1).expand(N, U, S).reshape(N, K)
                    W_hat = torch.where(elem_mask, hats_flat[G], W_hat)
        # block scale bytes = sum over units S/G_chosen
        scale_bytes = 0
        chosen_counts = {}
        for gi, G in enumerate(Gs):
            cnt = int((best_idx == gi).sum().item())
            chosen_counts[G] = cnt
            unit_weight_count = sp["unit_weight_count"]
            scale_bytes += cnt * (unit_weight_count // G)
        blocks_used = {"blocks_total": scale_bytes, "scale_bytes": scale_bytes}
        units = sp["units_per_matrix"]
        used_G = None
    rel = relative_l2_percent(W, W_hat)
    # metadata: 2-bit group tag per selection unit + variable scale bytes + 4B matrix scale
    numel = N * K
    tag_bytes = math.ceil((2 * units) / 8) if units > 0 else 0
    matrix_scale_bytes = 4
    data_bytes = numel // 2
    meta_bytes = blocks_used["scale_bytes"] + matrix_scale_bytes + tag_bytes
    total_bytes = data_bytes + meta_bytes
    return {
        "W_hat": W_hat,
        "relative_l2_percent": rel,
        "chosen_G_counts": chosen_counts,
        "chosen_G_fractions": {G: chosen_counts.get(G, 0) / units for G in Gs} if units else {},
        "units": units,
        "scale_bytes": blocks_used["scale_bytes"],
        "group_tag_bytes": tag_bytes,
        "matrix_scale_bytes": matrix_scale_bytes,
        "total_metadata_bytes": meta_bytes,
        "total_storage_bytes": total_bytes,
        "theoretical_bits_per_weight": total_bytes * 8.0 / numel,
        "group_tag_bits_per_weight": (2 * units) / numel,
        "lambda": lam,
        "unit_granularity": unit_granularity,
    }


# ---------------------------------------------------------------------------
# Outlier-aware INT4
# ---------------------------------------------------------------------------
def quantize_int4_oa_clip(W: torch.Tensor, G: int, candidates: Sequence[float] = CLIP_CANDIDATES) -> dict:
    """Outlier-aware clipping: extended E4M3 block-scale candidate search for INT4."""
    W = _ensure_f32(W)
    amax = W.abs().max()
    if float(amax.item()) == 0.0:
        res = quantize_blocks(W, "int4_signed", G, torch.tensor(1.0), FIVE_CANDIDATES)
        return {**res, "amax": amax}
    g_int4 = amax / (448.0 * 7.0)
    res = quantize_blocks(W, "int4_signed", G, g_int4, candidates)
    return {**res, "g_int4": g_int4, "amax": amax}


def quantize_int4_oa_sparse(W: torch.Tensor, G: int = 32, k: int = 1) -> dict:
    """Outlier-aware sparse residual INT4: keep top-k |w| per block as BF16 side info.

    Remaining G-k weights in each block are quantized with Signed INT4 E4M3 five.
    Index bits = ceil(log2(G)) per outlier; value stored as BF16 (16 bits, exact for source BF16).
    """
    W = _ensure_f32(W)
    N, K = W.shape
    ng = K // G
    Wg = W.reshape(N, ng, G)
    absW = Wg.abs()
    # top-k positions by abs; deterministic tie by lower index
    vals, idx = torch.topk(absW, k=k, dim=-1, largest=True, sorted=True)
    # Build outlier mask
    mask = torch.zeros_like(Wg, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    # Outlier exact values (float32 source BF16 -> rounded side storage in BF16)
    outlier_vals = torch.gather(Wg, -1, idx)
    outlier_vals_bf16 = outlier_vals.to(torch.bfloat16).to(torch.float32)
    # Excluded weights matrix (set outliers to 0) for matrix scale and main quantization
    W_rem = torch.where(mask, torch.zeros_like(Wg), Wg)
    amax_rem = W_rem.abs().max()
    if float(amax_rem.item()) == 0.0:
        hat_rem_g = torch.zeros_like(Wg)
        block_sse = torch.zeros((N, ng), dtype=torch.float32)
        scale_codes = torch.zeros((N, ng), dtype=torch.uint8)
        weight_codes = torch.zeros((N, ng, G), dtype=torch.uint8)
        g_int4 = torch.zeros_like(amax_rem)
    else:
        g_int4 = amax_rem / (448.0 * 7.0)
        res = quantize_blocks(W_rem.reshape(N, K), "int4_signed", G, g_int4, FIVE_CANDIDATES)
        hat_rem_g = res["hat"].reshape(N, ng, G)
        block_sse = res["block_sse"]
        scale_codes = res["scale_codes"]
        weight_codes = res["weight_codes"]
    hat_g = hat_rem_g.clone()
    # restore exact outlier values reconstructed from BF16 side info
    hat_g.scatter_(-1, idx, outlier_vals_bf16)
    # block error includes restored outliers (zero error except BF16 rounding from fp32 original)
    diff = hat_g - Wg
    block_sse = (diff * diff).sum(dim=-1).to(torch.float32)
    numel = N * K
    index_bits = math.ceil(math.log2(G))
    outlier_bits_per_block = k * (index_bits + 16)
    data_bytes = numel // 2
    scale_bytes = numel // G
    matrix_scale_bytes = 4
    outlier_bytes_per_block = math.ceil(outlier_bits_per_block / 8) if k > 0 else 0
    outlier_metadata_bytes = (N * ng) * outlier_bytes_per_block
    metadata_bytes = scale_bytes + matrix_scale_bytes + outlier_metadata_bytes
    total_bytes = data_bytes + metadata_bytes
    return {
        "hat": hat_g.reshape(N, K),
        "block_sse": block_sse,
        "scale_codes": scale_codes,
        "weight_codes": weight_codes,
        "outlier_idx": idx,
        "outlier_vals_bf16": outlier_vals_bf16,
        "outlier_mask": mask,
        "g_int4": g_int4,
        "outlier_index_bits": index_bits,
        "outlier_bits_per_block": outlier_bits_per_block,
        "outlier_metadata_bytes": outlier_metadata_bytes,
        "data_bytes": data_bytes,
        "block_scale_bytes": scale_bytes,
        "matrix_scale_bytes": matrix_scale_bytes,
        "total_metadata_bytes": metadata_bytes,
        "total_storage_bytes": total_bytes,
        "theoretical_bits_per_weight": total_bytes * 8.0 / numel,
        "relative_l2_percent": relative_l2_percent(W, hat_g.reshape(N, K)),
    }


# ---------------------------------------------------------------------------
# Block-level distribution analysis helpers
# ---------------------------------------------------------------------------
def block_feature_and_gain(W: torch.Tensor, G: int, sse_int4: torch.Tensor,
                           sse_fp4: torch.Tensor) -> dict:
    """Compute per-block dynamic range ratio and FP4 gain statistics.

    gain_block = max(0, sse_int4 - sse_fp4) for blocks choosing FP4.
    """
    W = _ensure_f32(W)
    N, K = W.shape
    ng = K // G
    Wg = W.reshape(N, ng, G)
    absmax = Wg.abs().amax(dim=-1)
    mean_abs = Wg.abs().mean(dim=-1)
    rms = torch.sqrt(Wg.pow(2).mean(dim=-1))
    ratio_meanabs = absmax / torch.clamp(mean_abs, min=1e-30)
    ratio_rms = absmax / torch.clamp(rms, min=1e-30)
    mask_fp4 = sse_fp4 < sse_int4
    gain = torch.clamp(sse_int4 - sse_fp4, min=0.0)
    total_gain = float(gain.sum().item())
    n_blocks = int(N * ng)
    fp4_count = int(mask_fp4.sum().item())
    # top gain shares
    flat_gain = gain.reshape(-1)
    k_sorted = torch.sort(flat_gain, descending=True).values
    def top_share(frac):
        if total_gain <= 0:
            return 0.0
        m = max(1, int(round(n_blocks * frac)))
        return float(k_sorted[:m].sum().item() / total_gain)
    mean_ratio_fp4 = float(ratio_meanabs[mask_fp4].mean().item()) if fp4_count > 0 else 0.0
    mean_ratio_int4 = float(ratio_meanabs[~mask_fp4].mean().item()) if fp4_count < n_blocks else 0.0
    # Spearman correlation between ratio_meanabs and gain (global flattened)
    def _rank(a):
        order = torch.argsort(a)
        ranks = torch.empty_like(a, dtype=torch.float64)
        ranks[order] = torch.arange(len(a), dtype=torch.float64)
        return ranks
    # Avoid expensive full rank if huge? blocks per matrix <=65536 for G16, okay.
    rf = ratio_meanabs.reshape(-1).to(torch.float64)
    gf = flat_gain.to(torch.float64)
    rc = rf - rf.mean()
    gc = gf - gf.mean()
    den = torch.sqrt((rc * rc).sum() * (gc * gc).sum())
    pearson = float((rc * gc).sum() / den) if float(den.item()) > 0 else float("nan")
    # rank correlation using average ties approximation via argsort is fine for screening;
    # use torch.argsort stable ranks (ties rare for continuous weights)
    rrf = torch.argsort(torch.argsort(rf)).to(torch.float64)
    rgf = torch.argsort(torch.argsort(gf)).to(torch.float64)
    rc = rrf - rrf.mean(); gc = rgf - rgf.mean()
    den = torch.sqrt((rc * rc).sum() * (gc * gc).sum())
    spearman = float((rc * gc).sum() / den) if float(den.item()) > 0 else float("nan")
    return {
        "n_blocks": n_blocks,
        "fp4_blocks": fp4_count,
        "fp4_block_fraction": fp4_count / n_blocks if n_blocks else 0.0,
        "total_gain_ss": total_gain,
        "top1_gain_share": top_share(0.01),
        "top5_gain_share": top_share(0.05),
        "top10_gain_share": top_share(0.10),
        "mean_ratio_fp4": mean_ratio_fp4,
        "mean_ratio_int4": mean_ratio_int4,
        "ratio_gap_fp4_minus_int4": mean_ratio_fp4 - mean_ratio_int4,
        "pearson_ratio_gain": pearson,
        "spearman_ratio_gain": spearman,
    }
