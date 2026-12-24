"""Real CPU pack/unpack reference for Sign-bit Reuse Mixed INT4/FP4 encoding.

Block layout (G weights per block): G/2 bytes packed 4-bit weight codes followed by
1 byte scale/format byte. Total bytes per block = G/2 + 1 (G32 -> 17 bytes).

Scale/format byte:
  bit7    : format tag (0 = Signed INT4, 1 = E2M1 FP4)
  bit6..0 : original non-negative E4M3FN scale code (0..126; 127 is NaN / invalid)

Nibble order: even weight index in low nibble (bits0..3), odd index in high nibble.
Matrix scale: one FP32 matrix absmax stored separately (4 bytes little-endian);
decoder recovers g_int4=amax/(448*7), g_fp4=amax/(448*6) from the block format tag.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, Tuple

import torch

from explore_core import e2m1_decode_codes, e4m3fn_decode_codes


def encode_scale_byte(scale_codes: torch.Tensor, format_tags: torch.Tensor) -> torch.Tensor:
    sc = scale_codes.to(torch.uint8)
    ft = format_tags.to(torch.uint8)
    if bool(((sc & 0x80) != 0).any().item()):
        raise ValueError("scale_codes must be 7-bit non-negative E4M3 codes")
    if bool((sc == 127).any().item()):
        raise ValueError("scale_code 127 is NaN and invalid for scale storage")
    if bool((ft > 1).any().item()):
        raise ValueError("format tag must be 0/1")
    return ((ft & 1) << 7) | (sc & 0x7F)


def decode_scale_byte(encoded: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    enc = encoded.to(torch.uint8)
    tag = (enc >> 7) & 1
    code = enc & 0x7F
    if bool((code == 127).any().item()):
        raise ValueError("decoded scale code 127 is NaN / invalid")
    return tag.to(torch.uint8), code.to(torch.uint8)


def pack_blocks(weight_codes: torch.Tensor, scale_codes: torch.Tensor,
                format_tags: torch.Tensor) -> torch.Tensor:
    """Pack block 4-bit codes + scale/tag byte into uint8 blocks [..., G//2+1]."""
    if weight_codes.dtype != torch.uint8:
        weight_codes = weight_codes.to(torch.uint8)
    if weight_codes.shape[-1] % 2 != 0:
        raise ValueError("G must be even for 4-bit packing")
    G = weight_codes.shape[-1]
    if bool((weight_codes > 15).any().item()):
        raise ValueError("4-bit weight codes must be in 0..15")
    lo = weight_codes[..., 0::2]
    hi = weight_codes[..., 1::2]
    data_bytes = lo | (hi << 4)
    scale_byte = encode_scale_byte(scale_codes, format_tags).unsqueeze(-1)
    return torch.cat([data_bytes, scale_byte], dim=-1)


def unpack_blocks(packed: torch.Tensor, G: int) -> Dict[str, torch.Tensor]:
    expected_last = G // 2 + 1
    if packed.ndim < 2 or packed.shape[-1] != expected_last:
        raise ValueError(f"packed last dim {packed.shape[-1]} != {expected_last}")
    data = packed[..., :-1].to(torch.uint8)
    scale_byte = packed[..., -1]
    tag, scale_code = decode_scale_byte(scale_byte)
    lo = data & 0x0F
    hi = (data >> 4) & 0x0F
    codes = torch.empty(packed.shape[:-1] + (G,), dtype=torch.uint8, device=packed.device)
    codes[..., 0::2] = lo
    codes[..., 1::2] = hi
    return {"weight_codes": codes, "scale_codes": scale_code, "format_tags": tag}


def pack_amax_fp32(amax: float) -> bytes:
    return struct.pack("<f", float(amax))


def unpack_amax_fp32(raw: bytes) -> float:
    if len(raw) != 4:
        raise ValueError("FP32 amax header must be exactly 4 bytes")
    return struct.unpack("<f", raw)[0]


def reconstruct_from_packed(packed: torch.Tensor, G: int, amax: float) -> torch.Tensor:
    """Decode packed blocks [N, ng, G/2+1] back to QDQ weights [N, K]."""
    if packed.ndim != 3:
        raise ValueError("packed blocks expected shape [N, ng, G/2+1]")
    N, ng, _ = packed.shape
    K = ng * G
    up = unpack_blocks(packed, G)
    codes = up["weight_codes"]  # [N,ng,G]
    tags = up["format_tags"]  # [N,ng]
    scale_codes = up["scale_codes"]  # [N,ng]
    e4_val = e4m3fn_decode_codes(scale_codes)  # [N,ng]
    amax_t = torch.tensor(float(amax), dtype=torch.float32)
    if float(amax_t.item()) == 0.0:
        g_int4 = torch.zeros_like(amax_t)
        g_fp4 = torch.zeros_like(amax_t)
    else:
        g_int4 = amax_t / (448.0 * 7.0)
        g_fp4 = amax_t / (448.0 * 6.0)
    g_block = torch.where(tags == 1, g_fp4, g_int4)
    scale = g_block * e4_val  # [N,ng]

    c = codes.to(torch.long)
    int4_signed = torch.where(c >= 8, (c - 16).to(torch.float32), c.to(torch.float32))
    fp4_vals = e2m1_decode_codes(codes)
    vals = torch.where((tags == 1).unsqueeze(-1), fp4_vals, int4_signed)
    W_hat = (vals * scale.unsqueeze(-1)).reshape(N, K)
    return W_hat


def pack_mixed_from_block_results(int4_res: dict, fp4_res: dict,
                                  fp4_mask: torch.Tensor, G: int) -> torch.Tensor:
    """Pack the per-block selected format from precomputed block results.

    fp4_mask: bool [N, K/G], True => select FP4 for that base block.
    """
    mask = fp4_mask.to(torch.bool)
    codes = torch.where(mask.unsqueeze(-1), fp4_res["weight_codes"], int4_res["weight_codes"])
    scales = torch.where(mask, fp4_res["scale_codes"], int4_res["scale_codes"])
    tags = mask.to(torch.uint8)
    return pack_blocks(codes, scales, tags)


def unpack_reference_python(packed_rows, G: int, amax: float):
    """Independent pure-Python reference decoder for cross-checking (list of rows of blocks).

    packed_rows: list of list of bytes (each block bytes length G/2+1).
    Returns list of list of decoded float values.
    """
    # codebook tables independent of production tensors
    e4_table = []
    for code in range(128):
        if code == 127:
            e4_table.append(float("nan"))
        else:
            e = code >> 3
            m = code & 7
            e4_table.append(m * (2.0 ** -9) if e == 0 else (8 + m) * (2.0 ** (e - 10)))
    fp4_mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    out = []
    for row_blocks in packed_rows:
        row_vals = []
        for blk in row_blocks:
            blk = list(blk)
            scale_byte = blk[-1]
            tag = (scale_byte >> 7) & 1
            scode = scale_byte & 0x7F
            if scode == 127:
                raise ValueError("NaN scale code")
            e4 = e4_table[scode]
            qmax = 6.0 if tag == 1 else 7.0
            g = amax / (448.0 * qmax) if amax != 0.0 else 0.0
            scale = g * e4
            codes = []
            for b in blk[:-1]:
                codes.append(b & 0x0F)
                codes.append((b >> 4) & 0x0F)
            if tag == 0:
                vals = [float(c - 16 if c >= 8 else c) for c in codes]
            else:
                vals = []
                for c in codes:
                    mag = fp4_mag[c & 7]
                    vals.append(-mag if (c >> 3) & 1 else mag)
            row_vals.extend([v * scale for v in vals])
        out.append(row_vals)
    return out
