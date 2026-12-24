"""QDQ quantizers for Issue #89 offline weight reconstruction experiments.

All quantizers operate on a float32 weight matrix W with shape [N, K].
Quantization groups are contiguous along the last dimension (K) within each
output channel (row), never across output channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

torch.set_grad_enabled(False)


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    method: str
    element_format: str
    group_size: Optional[int]  # None means full row (K)
    scale_dtype: str
    search_method: str
    scale_bits: int
    matrix_scale_bits: int
    data_bits: int
    qmin: Optional[float] = None
    qmax: Optional[float] = None


METHOD_SPECS: List[MethodSpec] = [
    MethodSpec(
        "01", "sym_int8_row_fp32_max", "int8_sym", None, "fp32", "max",
        scale_bits=32, matrix_scale_bits=0, data_bits=8, qmin=-127, qmax=127,
    ),
    MethodSpec(
        "02", "sym_int4_g32_bf16_max", "int4_sym", 32, "bf16", "max",
        scale_bits=16, matrix_scale_bits=0, data_bits=4, qmin=-7, qmax=7,
    ),
    MethodSpec(
        "03", "signed_int4_g32_e8m0_dual", "int4_signed", 32, "e8m0", "dual_exponent",
        scale_bits=8, matrix_scale_bits=0, data_bits=4, qmin=-8, qmax=7,
    ),
    MethodSpec(
        "04", "mxfp4_e2m1_g32_e8m0_single", "e2m1", 32, "e8m0", "max",
        scale_bits=8, matrix_scale_bits=0, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "05", "mxfp4_e2m1_g32_e8m0_dual", "e2m1", 32, "e8m0", "dual_exponent",
        scale_bits=8, matrix_scale_bits=0, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "06", "e2m1_g32_e4m3_max", "e2m1", 32, "e4m3", "max",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "07", "e2m1_g32_e4m3_five", "e2m1", 32, "e4m3", "five_candidates",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "08", "signed_int4_g32_e4m3_max", "int4_signed", 32, "e4m3", "max",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=-8, qmax=7,
    ),
    MethodSpec(
        "09", "signed_int4_g32_e4m3_five", "int4_signed", 32, "e4m3", "five_candidates",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=-8, qmax=7,
    ),
    MethodSpec(
        "10", "nvfp4like_e2m1_g16_e4m3_max", "e2m1", 16, "e4m3", "max",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "11", "nvfp4like_e2m1_g16_e4m3_five", "e2m1", 16, "e4m3", "five_candidates",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=None, qmax=6,
    ),
    MethodSpec(
        "12", "signed_int4_g16_e4m3_five", "int4_signed", 16, "e4m3", "five_candidates",
        scale_bits=8, matrix_scale_bits=32, data_bits=4, qmin=-8, qmax=7,
    ),
]

METHOD_BY_KEY: Dict[str, MethodSpec] = {}
for _s in METHOD_SPECS:
    METHOD_BY_KEY[_s.method_id] = _s
    METHOD_BY_KEY[_s.method] = _s
    METHOD_BY_KEY[f"{_s.method_id}_{_s.method}"] = _s

FIVE_CANDIDATES = (1.0, 0.9375, 0.875, 0.8125, 0.75)


def get_method_spec(key: str) -> MethodSpec:
    return METHOD_BY_KEY[key]


def _check_finite(name: str, x: torch.Tensor) -> None:
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or Inf")


def _ensure_f32(W: torch.Tensor) -> torch.Tensor:
    if not isinstance(W, torch.Tensor):
        W = torch.as_tensor(W)
    W = W.to(torch.float32)
    _check_finite("weight matrix", W)
    if W.ndim != 2:
        raise ValueError(f"expected 2D matrix [N,K], got shape {tuple(W.shape)}")
    return W


# ---------------------------------------------------------------------------
# E2M1 and integer element rounding
# ---------------------------------------------------------------------------
def e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values to FP4 E2M1 codebook values (sign preserved).

    Magnitudes: [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    Nearest value; exact midpoints choose the even magnitude code; saturation
    above the largest representable magnitude.
    Code parity is the parity of the 3-bit magnitude code (sign bit is a
    constant 8, so full-code parity is equivalent).
    """
    _check_finite("E2M1 input", x)
    a = x.abs()
    mag = torch.where(
        a <= 0.25,
        torch.zeros_like(a),
        torch.where(
            a < 0.75,
            torch.full_like(a, 0.5),
            torch.where(
                a <= 1.25,
                torch.ones_like(a),
                torch.where(
                    a < 1.75,
                    torch.full_like(a, 1.5),
                    torch.where(
                        a <= 2.5,
                        torch.full_like(a, 2.0),
                        torch.where(
                            a < 3.5,
                            torch.full_like(a, 3.0),
                            torch.where(a <= 5.0, torch.full_like(a, 4.0), torch.full_like(a, 6.0)),
                        ),
                    ),
                ),
            ),
        ),
    )
    return torch.where(x < 0, -mag, mag)


def int_round(x: torch.Tensor, qmin: float, qmax: float) -> torch.Tensor:
    """Round-to-nearest-even integer quantization with saturation."""
    _check_finite("integer quantization input", x)
    return torch.clamp(torch.round(x), qmin, qmax)


def _e4m3_codebook_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    vals = []
    codes = []
    for code in range(127):  # 0..126 are finite positive values; 127 is NaN
        exp_field = code >> 3
        mant = code & 7
        if exp_field == 0:
            val = mant * (2.0 ** -9)
        else:
            val = (8 + mant) * (2.0 ** (exp_field - 10))
        vals.append(val)
        codes.append(code)
    return torch.tensor(vals, dtype=torch.float32), torch.tensor(codes, dtype=torch.int64)


_E4M3_VALS, _E4M3_CODES = _e4m3_codebook_tensors()


def e4m3fn_round_fallback(x: torch.Tensor) -> torch.Tensor:
    """Software E4M3FN round-to-nearest-even with finite saturation at 448.

    This fallback is vectorized via searchsorted against the sorted codebook.
    It is used only if the PyTorch build lacks torch.float8_e4m3fn.
    """
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32)
    x = x.to(torch.float32)
    nan_mask = torch.isnan(x)
    sign = torch.where(x < 0, -1.0, 1.0)
    a = x.abs()
    inf_mask = torch.isinf(a)
    a_clamped = torch.where(inf_mask, torch.full_like(a, 448.0), a)

    vals = _E4M3_VALS
    idx_right = torch.searchsorted(vals, a_clamped, right=True)
    idx_right = idx_right.clamp(1, vals.numel() - 1)
    idx_left = idx_right - 1
    left_val = vals[idx_left]
    right_val = vals[idx_right]

    left_diff = a_clamped - left_val
    right_diff = right_val - a_clamped
    choose_left = left_diff < right_diff
    tie = left_diff == right_diff
    even_left = (idx_left % 2) == 0
    choose_left = torch.where(tie, even_left, choose_left)

    # Values >= 448 saturate to 448; searchsorted above max gives idx_right=len
    above = a_clamped >= vals[-1]
    nearest = torch.where(above, torch.full_like(a, vals[-1]),
                          torch.where(choose_left, left_val, right_val))
    out = sign * nearest
    out = torch.where(nan_mask, torch.full_like(out, float("nan")), out)
    return out


def e4m3fn_round(x: torch.Tensor) -> torch.Tensor:
    """Round positive/real fp32 values to actual E4M3FN representable values."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32)
    x = x.to(torch.float32)
    if hasattr(torch, "float8_e4m3fn"):
        return x.to(torch.float8_e4m3fn).to(torch.float32)
    return e4m3fn_round_fallback(x)


# ---------------------------------------------------------------------------
# Group helpers
# ---------------------------------------------------------------------------
def _reshape_groups(W: torch.Tensor, G: int) -> torch.Tensor:
    N, K = W.shape
    if K % G != 0:
        raise ValueError(f"K={K} is not divisible by group size G={G}")
    return W.reshape(N, K // G, G)


def _quantize_with_scale(x: torch.Tensor, scale: torch.Tensor, element_format: str,
                         qmin: Optional[float], qmax: Optional[float]) -> torch.Tensor:
    """QDQ a grouped tensor x [N, ng, G] with scales broadcastable [N, ng, 1]."""
    nonzero_scale = scale > 0
    safe = torch.where(nonzero_scale, scale, torch.ones_like(scale))
    scaled = x / safe
    if element_format == "e2m1":
        q = e2m1_round(scaled)
    elif element_format in ("int4_signed", "int4_sym", "int8_sym"):
        q = int_round(scaled, qmin, qmax)
    else:
        raise ValueError(f"unknown element format {element_format}")
    q = torch.where(nonzero_scale, q, torch.zeros_like(q))
    return q * scale


# ---------------------------------------------------------------------------
# Quantization methods
# ---------------------------------------------------------------------------
def quant_sym_int8_row_fp32_max(W: torch.Tensor) -> Dict[str, object]:
    W = _ensure_f32(W)
    N, K = W.shape
    amax = W.abs().amax(dim=1, keepdim=True)
    scale = amax / 127.0
    nonzero = scale > 0
    safe = torch.where(nonzero, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(W / safe), -127.0, 127.0)
    q = torch.where(nonzero, q, torch.zeros_like(q))
    W_hat = q * scale
    return {"W_hat": W_hat, "group_size": K, "stats": {}}


def quant_sym_int4_g32_bf16_max(W: torch.Tensor) -> Dict[str, object]:
    W = _ensure_f32(W)
    N, K = W.shape
    G = 32
    Wg = _reshape_groups(W, G)
    amax = Wg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).to(torch.bfloat16).to(torch.float32)
    W_hat_g = _quantize_with_scale(Wg, scale, "int4_sym", -7, 7)
    return {"W_hat": W_hat_g.reshape(N, K), "group_size": G, "stats": {}}


def _e8m0_candidates(amax: torch.Tensor, dual: bool) -> List[torch.Tensor]:
    # amax shape [N, ng, 1]; amax=0 blocks are handled by scale*quant->0.
    _, exp = torch.frexp(amax)  # amax = m * 2^exp, m in [0.5,1)
    e0 = (exp - 1 - 2).clamp(-127, 127)
    ones = torch.ones_like(amax)
    s0 = torch.ldexp(ones, e0)
    if not dual:
        return [s0]
    e1 = (e0 + 1).clamp(-127, 127)
    s1 = torch.ldexp(torch.ones_like(amax), e1)
    return [s0, s1]


def _quant_g_e8m0(W: torch.Tensor, dual: bool, element_format: str,
                  qmin: Optional[float], qmax: Optional[float]) -> Dict[str, object]:
    W = _ensure_f32(W)
    N, K = W.shape
    G = 32
    Wg = _reshape_groups(W, G)
    amax = Wg.abs().amax(dim=-1, keepdim=True)
    scales = _e8m0_candidates(amax, dual)
    if not dual:
        W_hat_g = _quantize_with_scale(Wg, scales[0], element_format, qmin, qmax)
        return {"W_hat": W_hat_g.reshape(N, K), "group_size": G,
                "stats": {"selected_large_scale_blocks": 0}}
    hats = []
    sses = []
    for s in scales:
        h = _quantize_with_scale(Wg, s, element_format, qmin, qmax)
        hats.append(h)
        sses.append((h - Wg).pow(2).sum(dim=-1, keepdim=True))
    choose_large = sses[1] < sses[0]
    count_large = int(choose_large.sum().item())
    W_hat_g = torch.where(choose_large, hats[1], hats[0])
    return {"W_hat": W_hat_g.reshape(N, K), "group_size": G,
            "stats": {"selected_large_scale_blocks": count_large}}


def quant_mxfp4_e2m1_g32_e8m0_single(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e8m0(W, dual=False, element_format="e2m1", qmin=None, qmax=6)


def quant_mxfp4_e2m1_g32_e8m0_dual(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e8m0(W, dual=True, element_format="e2m1", qmin=None, qmax=6)


def quant_signed_int4_g32_e8m0_dual(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e8m0(W, dual=True, element_format="int4_signed", qmin=-8, qmax=7)


def _quant_g_e4m3(W: torch.Tensor, element_format: str, qmin: Optional[float],
                  qmax: float, group_size: int,
                  candidates: Sequence[float]) -> Dict[str, object]:
    W = _ensure_f32(W)
    N, K = W.shape
    G = group_size
    Wg = _reshape_groups(W, G)
    amax_matrix = W.abs().max()
    if float(amax_matrix.item()) == 0.0:
        return {"W_hat": torch.zeros_like(W), "group_size": G,
                "stats": {"chosen_candidate_counts": {str(candidates[0]): N * (K // G)}}}
    g = amax_matrix / (448.0 * qmax)
    denom = g * qmax
    amax_b = Wg.abs().amax(dim=-1, keepdim=True)
    if float(g.item()) == 0.0 or float(denom.item()) == 0.0:
        return {"W_hat": torch.zeros_like(W), "group_size": G,
                "stats": {"chosen_candidate_counts": {str(candidates[0]): N * (K // G)}}}

    best_hat = None
    best_sse = None
    chosen_idx = torch.zeros_like(amax_b, dtype=torch.int64)
    for ci, r in enumerate(candidates):
        ratio = (r * amax_b) / denom
        e4_val = e4m3fn_round(ratio)
        scale = g * e4_val
        hat = _quantize_with_scale(Wg, scale, element_format, qmin, qmax)
        sse = (hat - Wg).pow(2).sum(dim=-1, keepdim=True)
        if best_hat is None:
            best_hat = hat
            best_sse = sse
        else:
            better = sse < best_sse
            best_hat = torch.where(better, hat, best_hat)
            best_sse = torch.where(better, sse, best_sse)
            chosen_idx = torch.where(better, torch.full_like(chosen_idx, ci), chosen_idx)
    counts = {}
    for ci, r in enumerate(candidates):
        counts[str(r)] = int((chosen_idx == ci).sum().item())
    return {"W_hat": best_hat.reshape(N, K), "group_size": G,
            "stats": {"chosen_candidate_counts": counts}}


def quant_e2m1_g32_e4m3_max(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "e2m1", None, 6.0, 32, (1.0,))


def quant_e2m1_g32_e4m3_five(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "e2m1", None, 6.0, 32, FIVE_CANDIDATES)


def quant_signed_int4_g32_e4m3_max(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "int4_signed", -8.0, 7.0, 32, (1.0,))


def quant_signed_int4_g32_e4m3_five(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "int4_signed", -8.0, 7.0, 32, FIVE_CANDIDATES)


def quant_nvfp4like_e2m1_g16_e4m3_max(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "e2m1", None, 6.0, 16, (1.0,))


def quant_nvfp4like_e2m1_g16_e4m3_five(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "e2m1", None, 6.0, 16, FIVE_CANDIDATES)


def quant_signed_int4_g16_e4m3_five(W: torch.Tensor) -> Dict[str, object]:
    return _quant_g_e4m3(W, "int4_signed", -8.0, 7.0, 16, FIVE_CANDIDATES)


def quantize_ablation(W: torch.Tensor, element_format: str, group_size: int) -> Dict[str, object]:
    """E4M3 scale + FP32 matrix scale + Five Candidates at arbitrary G."""
    if element_format == "e2m1":
        return _quant_g_e4m3(W, "e2m1", None, 6.0, group_size, FIVE_CANDIDATES)
    if element_format == "int4_signed":
        return _quant_g_e4m3(W, "int4_signed", -8.0, 7.0, group_size, FIVE_CANDIDATES)
    raise ValueError(f"unsupported ablation element_format {element_format}")


_DISPATCH = {
    "01": quant_sym_int8_row_fp32_max,
    "02": quant_sym_int4_g32_bf16_max,
    "03": quant_signed_int4_g32_e8m0_dual,
    "04": quant_mxfp4_e2m1_g32_e8m0_single,
    "05": quant_mxfp4_e2m1_g32_e8m0_dual,
    "06": quant_e2m1_g32_e4m3_max,
    "07": quant_e2m1_g32_e4m3_five,
    "08": quant_signed_int4_g32_e4m3_max,
    "09": quant_signed_int4_g32_e4m3_five,
    "10": quant_nvfp4like_e2m1_g16_e4m3_max,
    "11": quant_nvfp4like_e2m1_g16_e4m3_five,
    "12": quant_signed_int4_g16_e4m3_five,
}


def quantize_matrix(W: torch.Tensor, method_key: str) -> Dict[str, object]:
    spec = get_method_spec(method_key)
    out = _DISPATCH[spec.method_id](W)
    out["method_spec"] = spec
    out["group_size"] = out.get("group_size", spec.group_size)
    return out


# ---------------------------------------------------------------------------
# Theoretical storage accounting
# ---------------------------------------------------------------------------
def theoretical_storage(N: int, K: int, spec: MethodSpec, group_size: Optional[int] = None) -> Dict[str, float]:
    """Theoretical storage for one [N,K] matrix under a method spec.

    Returns exact byte counts for data, block scales, and matrix-level scales,
    plus bits per weight.
    """
    numel = N * K
    data_bits_total = numel * spec.data_bits
    data_bytes = data_bits_total // 8

    if spec.method_id == "01":
        # one FP32 scale per output channel
        scale_bytes = N * 4
        matrix_scale_bytes = 0
    else:
        G = group_size if group_size is not None else spec.group_size
        assert G is not None
        num_blocks = numel // G
        assert numel % G == 0
        scale_bytes = num_blocks * (spec.scale_bits // 8)
        matrix_scale_bytes = spec.matrix_scale_bits // 8
    total_bytes = data_bytes + scale_bytes + matrix_scale_bytes
    return {
        "theoretical_bits_per_weight": total_bytes * 8.0 / numel,
        "theoretical_storage_bytes": int(total_bytes),
        "data_bytes": int(data_bytes),
        "scale_bytes": int(scale_bytes),
        "matrix_scale_bytes": int(matrix_scale_bytes),
    }
