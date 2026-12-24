"""Memory-efficient reader for the original Qwen4-35B-A3B BF16 checkpoint.

Only the requested layer/expert slices are read from safetensors shards; the
full [256, 1024, 2048] routed-expert stacks are never materialized.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

MODEL_DIR_DEFAULT = "/mnt/moark-models/Qwen4-35B-A3B"
INDEX_REFERENCE_SHA256 = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
INDEX_REFERENCE_REVISION = "e1afcbda52244ae4d03ce71f34e151c7fb412037"

GATE_UP_KEY = "model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
DOWN_KEY = "model.language_model.layers.{layer}.mlp.experts.down_proj"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor_bytes(t: torch.Tensor) -> str:
    """SHA-256 of the raw little-endian storage bytes of a contiguous tensor."""
    raw = t.detach().cpu().contiguous()
    if raw.dtype == torch.bfloat16:
        raw_u8 = raw.view(torch.uint8).numpy()
    else:
        raw_u8 = raw.view(torch.uint8).numpy()
    return hashlib.sha256(raw_u8.tobytes()).hexdigest()


@dataclass
class ExpertWeights:
    layer: int
    expert: int
    gate: torch.Tensor  # float32 [512, 2048]
    up: torch.Tensor    # float32 [512, 2048]
    down: torch.Tensor  # float32 [2048, 512]
    raw_hashes: Dict[str, str]

    def get(self, projection: str) -> torch.Tensor:
        if projection == "gate":
            return self.gate
        if projection == "up":
            return self.up
        if projection == "down":
            return self.down
        raise ValueError(f"unknown projection {projection}")


class Qwen4BF16Reader:
    def __init__(self, model_dir: str = MODEL_DIR_DEFAULT, verify_index: bool = True):
        self.model_dir = model_dir
        self.index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(self.index_path)
        self.index_sha256 = sha256_file(self.index_path)
        if verify_index and self.index_sha256 != INDEX_REFERENCE_SHA256:
            raise ValueError(
                "model index SHA-256 mismatch: "
                f"got {self.index_sha256}, expected {INDEX_REFERENCE_SHA256}"
            )
        with open(self.index_path, "r") as fh:
            self.index = json.load(fh)
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self._handles: Dict[str, object] = {}

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    def _get_handle(self, shard: str):
        if shard not in self._handles:
            path = os.path.join(self.model_dir, shard)
            self._handles[shard] = safe_open(path, framework="pt", device="cpu")
            self._handles[shard].__enter__()
        return self._handles[shard]

    def _get_bf16_slice(self, key: str, index: int) -> torch.Tensor:
        shard = self.weight_map[key]
        f = self._get_handle(shard)
        sl = f.get_slice(key)
        t = sl[index]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        return t

    def model_info(self) -> dict:
        cfg_path = os.path.join(self.model_dir, "config.json")
        cfg = json.load(open(cfg_path))
        info = {
            "model_dir": self.model_dir,
            "index_sha256": self.index_sha256,
            "index_reference_sha256": INDEX_REFERENCE_SHA256,
            "index_match": self.index_sha256 == INDEX_REFERENCE_SHA256,
            "index_reference_revision": INDEX_REFERENCE_REVISION,
            "architectures": cfg.get("architectures"),
            "model_type": cfg.get("model_type"),
            "num_tensors_indexed": len(self.weight_map),
        }
        tc = cfg.get("text_config", {})
        info.update({
            "num_hidden_layers": tc.get("num_hidden_layers"),
            "hidden_size": tc.get("hidden_size"),
            "moe_intermediate_size": tc.get("moe_intermediate_size"),
            "num_experts": tc.get("num_experts"),
            "num_experts_per_tok": tc.get("num_experts_per_tok"),
            "dtype_field": tc.get("dtype"),
        })
        return info

    def get_expert(self, layer: int, expert: int, with_hashes: bool = True) -> ExpertWeights:
        gu_key = GATE_UP_KEY.format(layer=layer)
        down_key = DOWN_KEY.format(layer=layer)
        if gu_key not in self.weight_map:
            raise KeyError(f"missing tensor {gu_key}")
        if down_key not in self.weight_map:
            raise KeyError(f"missing tensor {down_key}")

        gate_up_bf16 = self._get_bf16_slice(gu_key, expert)
        down_bf16 = self._get_bf16_slice(down_key, expert)
        if gate_up_bf16.dtype != torch.bfloat16:
            raise TypeError(f"{gu_key} dtype is {gate_up_bf16.dtype}, expected bfloat16")
        if down_bf16.dtype != torch.bfloat16:
            raise TypeError(f"{down_key} dtype is {down_bf16.dtype}, expected bfloat16")
        if tuple(gate_up_bf16.shape) != (1024, 2048):
            raise ValueError(f"{gu_key}[{expert}] shape {tuple(gate_up_bf16.shape)} != (1024,2048)")
        if tuple(down_bf16.shape) != (2048, 512):
            raise ValueError(f"{down_key}[{expert}] shape {tuple(down_bf16.shape)} != (2048,512)")

        gate_bf16 = gate_up_bf16[:512].contiguous()
        up_bf16 = gate_up_bf16[512:].contiguous()
        down_bf16 = down_bf16.contiguous()
        hashes = {}
        if with_hashes:
            hashes = {
                "gate": sha256_tensor_bytes(gate_bf16),
                "up": sha256_tensor_bytes(up_bf16),
                "down": sha256_tensor_bytes(down_bf16),
            }
        return ExpertWeights(
            layer=layer,
            expert=expert,
            gate=gate_bf16.to(torch.float32),
            up=up_bf16.to(torch.float32),
            down=down_bf16.to(torch.float32),
            raw_hashes=hashes,
        )
