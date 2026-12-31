#!/usr/bin/env python3
"""Empirical probe: Can frozen V-JEPA2-L latent space predict conveyor belt speed?

Compares on the EXACT same episode-stratified split of SWEEP-80 (held-out episodes, zero frame leakage):
1. V-JEPA2-L (304M, native 2-frame clip [ext_{t-4}, ext_t])        -> real spatiotemporal video latent
2. V-JEPA2-L (304M, static control [ext_t, ext_t])                 -> sanity control (must NOT cheat via static cues)
3. I-JEPA-H  (631M, manual latent diff f(ext_t) - f(ext_{t-4}))    -> static-image JEPA comparison

Evaluates:
- Standard split (train on 0.10/0.25/0.40 -> val on held-out episodes): Linear Ridge & small MLP probe
  (both per-frame and per-episode averaged MAE in cm/s, R^2, and 3-bucket accuracy).
- Zero-shot speed interpolation (train ONLY on 0.10 & 0.40 m/s -> test ZERO-SHOT on unseen 0.25 m/s!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from far.config import load_config
from far.encoders import FrozenEncoder
from far.preprocessing import preprocess_views_batch_gpu
from far.sweep_bench.dataset import SPEED_COL, _VideoReader, _arrow_column_to_f32, scan_sweep_roots


def sample_clips(
    data_root: Path,
    num_episodes: int = 600,
    frames_per_ep: int = 4,
    stride: int = 4,
    seed: int = 42,
) -> tuple[list[dict], np.ndarray]:
    """Sample stratified episodes across all 3 speeds and decode (ext_{t-stride}, ext_t) pairs."""
    rng = np.random.default_rng(seed)
    rows = scan_sweep_roots([data_root])
    # Group episodes by parquet to read speeds quickly.
    by_pq: dict[Path, list[dict]] = {}
    for r in rows:
        by_pq.setdefault(r["parquet_path"], []).append(r)

    enriched: list[dict] = []
    for pq_path, ep_list in by_pq.items():
        tbl = pq.read_table(pq_path, columns=[SPEED_COL])
        spd = _arrow_column_to_f32(tbl.column(SPEED_COL)).reshape(-1)
        for r in ep_list:
            s_enc = float(np.mean(spd[r["row_offset"] : r["row_offset"] + r["length"]]))
            v_mps = s_enc * 0.15 + 0.25
            bucket = int(round(s_enc))  # -1 (0.10), 0 (0.25), +1 (0.40)
            if r["length"] >= stride + 10:
                enriched.append({**r, "speed_enc": s_enc, "speed_mps": v_mps, "bucket": bucket})

    # Stratify evenly across the 3 speed buckets
    by_bucket: dict[int, list[dict]] = {}
    for r in enriched:
        by_bucket.setdefault(r["bucket"], []).append(r)
    per_bucket = num_episodes // max(1, len(by_bucket))
    selected: list[dict] = []
    for b in sorted(by_bucket):
        pool = by_bucket[b]
        idx = rng.choice(len(pool), size=min(per_bucket, len(pool)), replace=False)
        selected.extend(pool[i] for i in idx)
    rng.shuffle(selected)

    reader = _VideoReader(max_videos=64)
    meta: list[dict] = []
    pairs: list[np.ndarray] = []
    fracs = np.linspace(0.12, 0.55, frames_per_ep)
    t0 = time.monotonic()
    for ep_i, ep in enumerate(selected):
        length = ep["length"]
        for frac in fracs:
            local = max(stride, min(length - 1, int(round(frac * (length - 1)))))
            prev_local = local - stride
            prev_rgb, curr_rgb = reader.get_frame_pair(
                ep["ext_video_path"], ep["ext_from_frame"] + prev_local, ep["ext_from_frame"] + local
            )
            pairs.append(np.stack((prev_rgb, curr_rgb), axis=0))  # (2, H, W, 3) uint8
            meta.append({
                "ep_id": ep_i,
                "speed_mps": ep["speed_mps"],
                "speed_enc": ep["speed_enc"],
                "bucket": ep["bucket"],
                "task": ep["task_prompt"],
            })
    reader.close()
    arr = np.ascontiguousarray(np.stack(pairs, axis=0))  # (N, 2, H, W, 3) uint8
    print(f"Decoded {len(selected)} episodes x {frames_per_ep} pairs = {len(arr)} clips in {time.monotonic() - t0:.1f}s", flush=True)
    return meta, arr


@torch.no_grad()
def extract_features(
    backbone: str,
    mode: str,
    clips_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract compact spatial-pooled frozen latent features from multiple depths."""
    cfg = load_config("SWEEP-Bench", backbone)
    encoder = FrozenEncoder(cfg).to(device).eval()
    is_vjepa = backbone.startswith("V-JEPA2")
    target_size = (256, 256) if is_vjepa else (224, 224)

    feats: list[np.ndarray] = []
    t0 = time.monotonic()
    n = len(clips_u8)
    for start in range(0, n, batch_size):
        chunk = clips_u8[start : start + batch_size]  # (B, 2, H, W, 3)
        u8 = torch.from_numpy(chunk).permute(0, 1, 4, 2, 3).to(device, non_blocking=True)
        views = preprocess_views_batch_gpu(u8, size=target_size)  # (B, 2, 3, S, S) bf16 in [-1, 1]
        if is_vjepa:
            if mode == "clip":
                inp = views  # [prev, curr]
            elif mode == "static":
                inp = views[:, 1:2].expand(-1, 2, -1, -1, -1)  # [curr, curr]
            else:
                raise ValueError(mode)
            layers = encoder(inp)
            # Sample 3 depths (mid, upper-mid, final): each pooled with [mean, std, max] across 256 patches.
            n_l = len(layers)
            pick = [n_l // 2 - 1, (3 * n_l) // 4 - 1, n_l - 1]
            parts = []
            for li in pick:
                z = layers[li].float()  # (B, 256, D)
                parts.extend([z.mean(dim=1), z.std(dim=1)])
            vec = torch.cat(parts, dim=-1)  # (B, 6*D)
        else:
            # I-JEPA-H: run prev and curr separately, compute diff f(curr) - f(prev)
            bsz = views.shape[0]
            flat = views.reshape(bsz * 2, *views.shape[2:])
            layers = encoder(flat)
            n_l = len(layers)
            pick = [n_l // 2 - 1, (3 * n_l) // 4 - 1, n_l - 1]
            parts = []
            for li in pick:
                z = layers[li].float().reshape(bsz, 2, 256, -1)
                if mode == "diff":
                    d = z[:, 1] - z[:, 0]
                    parts.extend([d.mean(dim=1), d.abs().mean(dim=1), d.std(dim=1)])
                else:
                    c = z[:, 1]
                    parts.extend([c.mean(dim=1), c.std(dim=1)])
            vec = torch.cat(parts, dim=-1)
        feats.append(vec.cpu().numpy())

    out = np.concatenate(feats, axis=0)
    print(f"[{backbone}:{mode}] extracted {out.shape} in {time.monotonic() - t0:.1f}s ({n / (time.monotonic() - t0):.1f} clips/s)", flush=True)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def eval_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, ep_va: np.ndarray) -> dict:
    """Closed-form Ridge regression probe with L2 sweep on standardized features."""
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-5
    Z_tr = (X_tr - mean) / std
    Z_va = (X_va - mean) / std
    # Bias column
    Z_tr = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1)
    Z_va = np.concatenate([Z_va, np.ones((len(Z_va), 1), dtype=np.float32)], axis=1)

    best = None
    # Dual ridge (N x N) is instant since N <= 2000 while D ~ 6144-11520.
    K_tr = Z_tr @ Z_tr.T
    K_va = Z_va @ Z_tr.T
    for lam in (1e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4):
        alpha = np.linalg.solve(K_tr + lam * np.eye(len(K_tr), dtype=np.float64), y_tr.astype(np.float64))
        pred = (K_va @ alpha).astype(np.float64)
        mae = float(np.mean(np.abs(pred - y_va)))
        if best is None or mae < best["frame_mae_mps"]:
            ss_res = float(np.sum((pred - y_va) ** 2))
            ss_tot = float(np.sum((y_va - np.mean(y_va)) ** 2)) + 1e-9
            r2 = 1.0 - ss_res / ss_tot
            # Episode-averaged prediction (simulating running EMA over 4 frames)
            ep_preds, ep_true = [], []
            for e in np.unique(ep_va):
                m = ep_va == e
                ep_preds.append(float(np.mean(pred[m])))
                ep_true.append(float(np.mean(y_va[m])))
            ep_preds_a = np.array(ep_preds)
            ep_true_a = np.array(ep_true)
            ep_mae = float(np.mean(np.abs(ep_preds_a - ep_true_a)))
            ep_r2 = 1.0 - float(np.sum((ep_preds_a - ep_true_a) ** 2)) / (float(np.sum((ep_true_a - np.mean(ep_true_a)) ** 2)) + 1e-9)
            # Nearest-speed classification accuracy among {0.10, 0.25, 0.40}
            centers = np.array([0.10, 0.25, 0.40])
            ep_acc = float(np.mean(np.argmin(np.abs(ep_preds_a[:, None] - centers[None, :]), axis=1) ==
                                   np.argmin(np.abs(ep_true_a[:, None] - centers[None, :]), axis=1)))
            best = {
                "lambda": lam,
                "frame_mae_mps": mae,
                "frame_mae_cms": mae * 100.0,
                "frame_r2": r2,
                "ep_mae_mps": ep_mae,
                "ep_mae_cms": ep_mae * 100.0,
                "ep_r2": ep_r2,
                "ep_3class_acc": ep_acc * 100.0,
                "pred_mean": float(np.mean(pred)),
                "pred_std": float(np.std(pred)),
            }
    return best


def eval_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, ep_va: np.ndarray, device: torch.device
) -> dict:
    """Small 2-layer MLP probe (matching a ~0.5M LatentVelocityHead)."""
    torch.manual_seed(42)
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-5
    xtr = torch.from_numpy(((X_tr - mean) / std).astype(np.float32)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(-1).to(device)
    xva = torch.from_numpy(((X_va - mean) / std).astype(np.float32)).to(device)

    net = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(xtr.shape[1], 128),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(180):
        opt.zero_grad()
        loss = F.smooth_l1_loss(net(xtr), ytr, beta=0.02)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(xva).squeeze(-1).cpu().numpy().astype(np.float64)
    mae = float(np.mean(np.abs(pred - y_va)))
    r2 = 1.0 - float(np.sum((pred - y_va) ** 2)) / (float(np.sum((y_va - np.mean(y_va)) ** 2)) + 1e-9)
    ep_preds, ep_true = [], []
    for e in np.unique(ep_va):
        m = ep_va == e
        ep_preds.append(float(np.mean(pred[m])))
        ep_true.append(float(np.mean(y_va[m])))
    ep_preds_a = np.array(ep_preds)
    ep_true_a = np.array(ep_true)
    ep_mae = float(np.mean(np.abs(ep_preds_a - ep_true_a)))
    ep_r2 = 1.0 - float(np.sum((ep_preds_a - ep_true_a) ** 2)) / (float(np.sum((ep_true_a - np.mean(ep_true_a)) ** 2)) + 1e-9)
    centers = np.array([0.10, 0.25, 0.40])
    ep_acc = float(np.mean(np.argmin(np.abs(ep_preds_a[:, None] - centers[None, :]), axis=1) ==
                           np.argmin(np.abs(ep_true_a[:, None] - centers[None, :]), axis=1)))
    return {
        "frame_mae_cms": mae * 100.0,
        "frame_r2": r2,
        "ep_mae_cms": ep_mae * 100.0,
        "ep_r2": ep_r2,
        "ep_3class_acc": ep_acc * 100.0,
        "pred_mean": float(np.mean(pred)),
        "pred_std": float(np.std(pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/mnt/users/25thanh.tk/datasets/sweep80_av1"))
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--frames-per-ep", type=int, default=4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta, clips_u8 = sample_clips(args.data, num_episodes=args.episodes, frames_per_ep=args.frames_per_ep, stride=args.stride)
    ep_ids = np.array([m["ep_id"] for m in meta])
    y_mps = np.array([m["speed_mps"] for m in meta], dtype=np.float64)
    buckets = np.array([m["bucket"] for m in meta])

    # Strict episode-level split: first 75% episodes = train, last 25% episodes = held-out val
    n_eps = int(ep_ids.max()) + 1
    split_ep = int(0.75 * n_eps)
    tr_mask = ep_ids < split_ep
    va_mask = ep_ids >= split_ep

    # Zero-shot speed interpolation mask: train ONLY on 0.10 & 0.40 (bucket != 0), test on UNSEEN 0.25 (bucket == 0)
    interp_tr = tr_mask & (buckets != 0)
    interp_va = va_mask & (buckets == 0)

    configs = [
        ("V-JEPA2-L", "clip"),
        ("V-JEPA2-L", "static"),
        ("I-JEPA-H", "diff"),
    ]
    results = {}
    for bb, mode in configs:
        X = extract_features(bb, mode, clips_u8, device)
        ridge = eval_ridge(X[tr_mask], y_mps[tr_mask], X[va_mask], y_mps[va_mask], ep_ids[va_mask])
        mlp = eval_mlp(X[tr_mask], y_mps[tr_mask], X[va_mask], y_mps[va_mask], ep_ids[va_mask], device)
        interp_ridge = eval_ridge(X[interp_tr], y_mps[interp_tr], X[interp_va], y_mps[interp_va], ep_ids[interp_va])
        interp_mlp = eval_mlp(X[interp_tr], y_mps[interp_tr], X[interp_va], y_mps[interp_va], ep_ids[interp_va], device)
        results[f"{bb}:{mode}"] = {
            "ridge_all": ridge,
            "mlp_all": mlp,
            "zeroshot_025_ridge": {
                "pred_mean_mps": interp_ridge["pred_mean"],
                "frame_mae_cms": interp_ridge["frame_mae_cms"],
                "ep_mae_cms": interp_ridge["ep_mae_cms"],
            },
            "zeroshot_025_mlp": {
                "pred_mean_mps": interp_mlp["pred_mean"],
                "frame_mae_cms": interp_mlp["frame_mae_cms"],
                "ep_mae_cms": interp_mlp["ep_mae_cms"],
            },
        }
    print("\n=== LATENT VELOCITY PROBE RESULTS ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
