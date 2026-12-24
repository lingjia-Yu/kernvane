"""Metrics for QDQ reconstruction and weight-distribution statistics."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict

import torch

from quantizers import MethodSpec, theoretical_storage


def reconstruction_metrics(W: torch.Tensor, W_hat: torch.Tensor,
                           spec: MethodSpec, group_size: int,
                           elapsed_time: float = 0.0) -> Dict[str, object]:
    W64 = W.detach().to(torch.float64)
    H64 = W_hat.detach().to(torch.float64)
    diff = H64 - W64
    norm_w = torch.linalg.vector_norm(W64)
    norm_d = torch.linalg.vector_norm(diff)
    norm_h = torch.linalg.vector_norm(H64)
    numel = W.numel()

    if float(norm_w.item()) == 0.0:
        rel_l2 = 0.0 if float(norm_d.item()) == 0.0 else float("inf")
    else:
        rel_l2 = 100.0 * float((norm_d / norm_w).item())

    if float(norm_w.item()) == 0.0 and float(norm_h.item()) == 0.0:
        cosine = 1.0
    elif float(norm_w.item()) == 0.0 or float(norm_h.item()) == 0.0:
        cosine = 0.0
    else:
        cosine = float((torch.sum(H64 * W64) / (norm_h * norm_w)).item())

    mse = float((diff * diff).mean().item())
    mae = float(diff.abs().mean().item())
    max_abs_err = float(diff.abs().max().item())
    storage = theoretical_storage(W.shape[0], W.shape[1], spec, group_size)

    out = OrderedDict()
    out["shape"] = f"{W.shape[0]}x{W.shape[1]}"
    out["numel"] = int(numel)
    out["quant_method"] = spec.method
    out["method_id"] = spec.method_id
    out["element_format"] = spec.element_format
    out["group_size"] = int(group_size)
    out["scale_dtype"] = spec.scale_dtype
    out["search_method"] = spec.search_method
    out["relative_l2_percent"] = rel_l2
    out["mse"] = mse
    out["mae"] = mae
    out["max_abs_error"] = max_abs_err
    out["cosine_similarity"] = cosine
    out["theoretical_bits_per_weight"] = storage["theoretical_bits_per_weight"]
    out["theoretical_storage_bytes"] = storage["theoretical_storage_bytes"]
    out["elapsed_time"] = float(elapsed_time)
    return out


def weight_statistics(W: torch.Tensor, G: int = 32) -> Dict[str, object]:
    """Distribution features of an original BF16 matrix (converted to fp32).

    Definitions (all computed in float64):
      mean = E[x]
      std  = sqrt(E[(x-mean)^2])                   (population, ddof=0)
      rms  = sqrt(E[x^2])
      excess_kurtosis = E[((x-mean)/std)^4] - 3
      percentiles use linear interpolation (numpy/torch default)
      outlier_ratio_kstd = fraction(|x-mean| > k*std)
      block_absmax/block_rms and block_absmax/block_mean_abs are computed
      per contiguous K-group of size G; blocks with zero denominator are
      excluded and reported via zero_block_ratio.
    """
    X = W.detach().to(torch.float64)
    numel = X.numel()
    mean = float(X.mean().item())
    xc = X - mean
    var = float((xc * xc).mean().item())
    std = var ** 0.5
    rms = float(torch.sqrt((X * X).mean()).item())
    max_abs = float(X.abs().max().item())
    absx = X.abs().reshape(-1)
    qs = torch.tensor([0.90, 0.95, 0.99, 0.999], dtype=torch.float64)
    p = torch.quantile(absx, qs).tolist()
    abs_p90, abs_p95, abs_p99, abs_p999 = [float(v) for v in p]
    if std > 0:
        z = xc / std
        excess_kurt = float((z.pow(4).mean() - 3.0).item())
        outlier3 = float((xc.abs() > 3.0 * std).to(torch.float64).mean().item())
        outlier5 = float((xc.abs() > 5.0 * std).to(torch.float64).mean().item())
    else:
        excess_kurt = 0.0
        outlier3 = 0.0
        outlier5 = 0.0
    zero_ratio = float((X == 0).to(torch.float64).mean().item())
    max_over_rms = max_abs / rms if rms > 0 else 0.0
    max_over_p99 = max_abs / abs_p99 if abs_p99 > 0 else 0.0

    N, K = W.shape
    if K % G != 0:
        raise ValueError(f"K={K} not divisible by G={G}")
    Xg = X.reshape(N, K // G, G)
    block_absmax = Xg.abs().amax(dim=-1)
    block_rms = torch.sqrt(Xg.pow(2).mean(dim=-1))
    block_mean_abs = Xg.abs().mean(dim=-1)
    total_blocks = block_absmax.numel()
    zero_blocks = int((block_absmax == 0).sum().item())

    valid_rms = block_rms > 0
    ratio_rms = block_absmax[valid_rms] / block_rms[valid_rms]
    valid_ma = block_mean_abs > 0
    ratio_ma = block_absmax[valid_ma] / block_mean_abs[valid_ma]

    def _mean_p95(v: torch.Tensor):
        if v.numel() == 0:
            return 0.0, 0.0
        return float(v.mean().item()), float(torch.quantile(v, 0.95).item())

    rms_mean, rms_p95 = _mean_p95(ratio_rms)
    ma_mean, ma_p95 = _mean_p95(ratio_ma)

    out = OrderedDict()
    out.update({
        "numel": int(numel),
        "mean": mean,
        "std": std,
        "rms": rms,
        "max_abs": max_abs,
        "abs_p90": abs_p90,
        "abs_p95": abs_p95,
        "abs_p99": abs_p99,
        "abs_p999": abs_p999,
        "excess_kurtosis": excess_kurt,
        "max_abs_over_rms": max_over_rms,
        "max_abs_over_abs_p99": max_over_p99,
        "zero_ratio": zero_ratio,
        "outlier_ratio_3std": outlier3,
        "outlier_ratio_5std": outlier5,
        "block_absmax_over_block_rms_mean": rms_mean,
        "block_absmax_over_block_rms_p95": rms_p95,
        "block_absmax_over_block_mean_abs_mean": ma_mean,
        "block_absmax_over_block_mean_abs_p95": ma_p95,
        "g_block_size": int(G),
        "total_blocks": int(total_blocks),
        "zero_blocks": zero_blocks,
        "zero_block_ratio": float(zero_blocks) / float(total_blocks) if total_blocks else 0.0,
    })
    return out
