"""Action normalization utilities for SWEEP-Bench 8-D Panda actions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor


def compute_norm_stats(actions: np.ndarray) -> dict[str, Any]:
    """Compute quantile, min/max, and mean/std statistics for actions `[N, A]`."""
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError(f"Expected non-empty 2D action array, got {arr.shape}")
    return {
        "action_dim": int(arr.shape[1]),
        "num_frames": int(len(arr)),
        "action": {
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
        },
    }


class SweepNormalizer:
    """Apply `meanstd`, `bounds_99`, `minmax`, or `identity` normalization to `[..., A]` actions."""

    def __init__(self, artifact: str | Path | Mapping[str, Any], mode: str = "meanstd") -> None:
        if mode not in {"meanstd", "bounds_99", "minmax", "identity"}:
            raise ValueError(f"Unsupported normalization mode: {mode!r}")
        payload = (
            dict(artifact)
            if isinstance(artifact, Mapping)
            else json.loads(Path(artifact).read_text(encoding="utf-8"))
        )
        self.artifact = payload
        self.mode = mode
        # Support both this repo's compact schema and liteva-sweep-bench's `norm_stats.action` schema.
        stats = payload["action"] if "action" in payload else payload["norm_stats"]["action"]
        self.action_dim = int(payload.get("action_dim", len(stats.get("mean", stats.get("q01", [])))))
        if mode == "meanstd":
            low, high = stats["mean"], stats["std"]
        elif mode == "bounds_99":
            low, high = stats["q01"], stats["q99"]
        elif mode == "minmax":
            low, high = stats["min"], stats["max"]
        else:
            low, high = [0.0] * self.action_dim, [1.0] * self.action_dim
        self.low = torch.tensor(low, dtype=torch.float32)
        self.high = torch.tensor(high, dtype=torch.float32)
        if self.low.shape != (self.action_dim,) or self.high.shape != (self.action_dim,):
            raise ValueError(f"Expected stats of length {self.action_dim}, got {tuple(self.low.shape)}")
        if not torch.isfinite(self.low).all() or not torch.isfinite(self.high).all():
            raise ValueError("Nonfinite action normalization statistics.")

    def normalize(self, action: Tensor) -> Tensor:
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"Action must end in dim {self.action_dim}, got {tuple(action.shape)}")
        low, high = self.low.to(action), self.high.to(action)
        if self.mode == "identity":
            return action
        if self.mode == "meanstd":
            return (action - low) / high.clamp_min(1e-6)
        return (action - low) / (high - low + 1e-6) * 2.0 - 1.0

    def unnormalize(self, action: Tensor) -> Tensor:
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"Action must end in dim {self.action_dim}, got {tuple(action.shape)}")
        low, high = self.low.to(action), self.high.to(action)
        if self.mode == "identity":
            return action
        if self.mode == "meanstd":
            return action * high.clamp_min(1e-6) + low
        return (action + 1.0) / 2.0 * (high - low + 1e-6) + low
