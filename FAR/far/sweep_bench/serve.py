"""SWEEP-Bench-compatible high-throughput WebSocket policy server for FAR (legacy & KineFlow-FAR sweep_v2).

Features:
- Dynamic async micro-batching across concurrent simulator clients (`--max-batch`, `--batch-wait-ms`).
- GPU-side batched uint8 -> bf16 preprocessing (`preprocess_views_batch_gpu`).
- Native `exterior_history: [-stride]` metadata so OpenPiDroidPolicy/FARPolicy sends exact `(ext_{t-4}, ext_t)`.
- Optional `torch.compile` (`--compile`) on CUDA for both hookless I-JEPA-H encoder and action head.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import difflib
import functools
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import msgpack
import numpy as np
import torch
import websockets.asyncio.server as _server
import websockets.exceptions
import websockets.frames

from far.encoders import FrozenEncoder
from far.model import FAR
from far.policy import autocast, load_head
from far.preprocessing import observation_images, preprocess_views_batch_gpu
from far.sweep_v2 import KineFlowFAR, MAX_PROMPT_TOKENS, PROMPT_VOCAB_SIZE, tokenize_prompt
from far.sweep_v3 import KineFlowFARv3
from . import EXPECTED_SCHEMA, encode_belt_speed
from .normalizer import SweepNormalizer

IMAGE_SIZE_WIRE = 224


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


def resolve_checkpoint_files(checkpoint: str | Path) -> tuple[Path, Path, Path]:
    path = Path(checkpoint).resolve()
    if path.is_dir():
        for name in ("ema.pt", "model.pt"):
            if (path / name).is_file():
                path = path / name
                break
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
    cfg_path = path.parent / "training_config.json"
    meta_path = path.parent / "sweep_meta.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path} next to checkpoint {path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path} next to checkpoint {path}")
    return path, cfg_path, meta_path


@dataclass
class _ConnState:
    """Per-WebSocket-client rolling history fallback, latent-speed EMA, and deterministic RNG state."""

    prev_ext: np.ndarray | None = None
    prev_joints: np.ndarray | None = None
    prev_prompt: str | None = None
    prev_speed: float | None = None
    ema_speed: float | None = None
    saw_motion: bool = False
    generator: torch.Generator | None = None


def _latest_1d(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim >= 2:
        arr = arr[-1]
    return arr.reshape(-1)


class FARCheckpointPolicy:
    """Self-contained FAR inference wrapper matching SWEEP-Bench's wire protocol."""

    MODEL = "far"

    def __init__(self, checkpoint: str | Path, *, device: str = "cuda", compile_model: bool = False) -> None:
        ckpt_path, cfg_path, meta_path = resolve_checkpoint_files(checkpoint)
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.sweep_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        model_cfg = self.config["model"]
        self.arch: str = str(model_cfg.get("arch", "legacy"))
        self.is_kineflow: bool = self.arch in ("sweep_v2", "sweep_v3")
        if self.is_kineflow:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.normalizer = SweepNormalizer(
            self.sweep_meta["normalization"]["artifact"],
            mode=self.sweep_meta["normalization"].get("mode", "meanstd"),
        )
        state_stats = self.sweep_meta.get("state_normalization")
        self.state_normalizer = SweepNormalizer(state_stats) if state_stats else None
        self.task_to_id: dict[str, int] = dict(self.sweep_meta["task_registry"])
        self.bench_schema: str = str(self.sweep_meta.get("bench_schema", EXPECTED_SCHEMA))
        self.replan_steps: int = int(self.config.get("replan_steps", 4 if self.is_kineflow else 8))
        self.horizon: int = int(model_cfg["horizon"])
        self.image_size: int = int(model_cfg.get("image_size", 224))
        self.delta_joints: bool = bool(model_cfg.get("delta_joints", False))
        self.history_frames: int = int(model_cfg.get("history_frames", 1))
        self.history_stride: int = int(model_cfg.get("history_stride", 4))
        self.prompt_vocab_size: int = int(model_cfg.get("prompt_vocab_size", PROMPT_VOCAB_SIZE))
        self.text_encoder_name: str | None = self.sweep_meta.get("text_encoder")
        self._unseen_text_cache: dict[str, torch.Tensor] = {}
        self._prompt_token_cache: dict[str, list[int]] = {}
        self._lazy_bert: tuple[Any, Any] | None = None
        self.speed_conditioned: bool = (
            bool(model_cfg.get("speed_conditioned", True))
            if self.is_kineflow
            else (self.state_normalizer is not None)
        )
        self.predict_speed: bool = bool(model_cfg.get("predict_speed", False)) if self.arch == "sweep_v3" else False
        self.speed_ema_alpha: float = float(os.environ.get("FAR_SPEED_EMA", "0.25"))
        env_steps = os.environ.get("FAR_ODE_STEPS")
        self.ode_steps: int | None = int(env_steps) if (env_steps and env_steps.strip()) else None
        self.deterministic: bool = os.environ.get("FAR_DETERMINISTIC", "0").strip() in ("1", "true", "True")
        self._warned_prompts: set[str] = set()
        self._batch_generator = torch.Generator(device=self.device)
        self._batch_generator.manual_seed(93001)

        encoder = FrozenEncoder(self.config)
        if self.arch == "sweep_v3":
            self.model = KineFlowFARv3(encoder, model_cfg)
        elif self.arch == "sweep_v2":
            self.model = KineFlowFAR(encoder, model_cfg)
        else:
            self.model = FAR(encoder, model_cfg)
        load_head(self.model.head, ckpt_path)
        self.model.to(self.device).eval().requires_grad_(False)
        if compile_model and self.device.type == "cuda":
            if getattr(self.model.encoder, "_hookless_ijepa", False) or getattr(self.model.encoder, "_hookless_vjepa2", False):
                self.model.encoder.compile(dynamic=True)
            self.model.head.compile(dynamic=True)

    def metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "model": self.MODEL,
            "arch": self.arch,
            "bench_schema": self.bench_schema,
            "action_horizon": self.horizon,
            "replan_every": self.replan_steps,
            "state_history_len": 1,
            "action_space": "joint_position",
            "speed_conditioned": self.speed_conditioned,
        }
        if self.is_kineflow and self.history_frames >= 2:
            # Native OpenPiDroidPolicy / FARPolicy protocol: client buffers exact ext_{t-stride} and clears on reset().
            meta["exterior_history"] = [-self.history_stride]
        return meta

    def resolve_task_id(self, prompt: str) -> int:
        if prompt in self.task_to_id:
            return self.task_to_id[prompt]
        matches = difflib.get_close_matches(prompt, list(self.task_to_id), n=1, cutoff=0.6)
        if matches:
            matched = matches[0]
            if prompt not in self._warned_prompts:
                logging.warning("Prompt %r not in task_registry; fuzzy-matched to %r", prompt, matched)
                self._warned_prompts.add(prompt)
            return self.task_to_id[matched]
        fallback = next(iter(self.task_to_id))
        if prompt not in self._warned_prompts:
            logging.warning("Prompt %r not in task_registry; falling back to %r", prompt, fallback)
            self._warned_prompts.add(prompt)
        return self.task_to_id[fallback]

    def _raw_joints(self, obs: dict[str, Any]) -> np.ndarray:
        return np.concatenate([_latest_1d(obs[f"observation/{key}_position"]) for key in ("joint", "gripper")])

    def _prompt_tokens(self, prompt: str) -> list[int]:
        toks = self._prompt_token_cache.get(prompt)
        if toks is None:
            toks = tokenize_prompt(prompt, vocab_size=self.prompt_vocab_size, max_tokens=MAX_PROMPT_TOKENS)
            self._prompt_token_cache[prompt] = toks
        return toks

    def _resolve_text_embed(self, prompt: str, task_id: int) -> torch.Tensor | None:
        if self.model.head.text_embed_dim <= 0:
            return None
        if prompt in self.task_to_id:
            return self.model.head.prompt_encoder.text_table[task_id]
        if self.text_encoder_name:
            if prompt not in self._unseen_text_cache:
                try:
                    if self._lazy_bert is None:
                        from transformers import AutoModel, AutoTokenizer

                        self._lazy_bert = (
                            AutoTokenizer.from_pretrained(self.text_encoder_name, local_files_only=True),
                            AutoModel.from_pretrained(self.text_encoder_name, local_files_only=True).eval(),
                        )
                    tok, bert = self._lazy_bert
                    inp = tok([prompt], padding=True, truncation=True, max_length=64, return_tensors="pt")
                    hidden = bert(**inp).last_hidden_state
                    mask = inp["attention_mask"].unsqueeze(-1).float()
                    raw = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                    pe = self.model.head.prompt_encoder
                    self._unseen_text_cache[prompt] = ((raw.to(self.device) - pe.text_mean) / pe.text_std).squeeze(0).detach()
                except Exception as exc:
                    logging.warning("Lazy BERT encoding failed for unseen prompt %r: %s", prompt, exc)
            if prompt in self._unseen_text_cache:
                return self._unseen_text_cache[prompt]
        return self.model.head.prompt_encoder.text_table[task_id]

    def state(self, obs: dict[str, Any]) -> torch.Tensor | None:
        """Joint state and belt speed encoded as `SweepBenchDataset` does, or None for a head without them."""
        if self.state_normalizer is None:
            return None
        if "belt_speed" not in obs:
            raise ValueError("This checkpoint needs belt_speed; run eval.py with --speed-token")
        joints = self._raw_joints(obs)
        speed = torch.tensor([encode_belt_speed(float(obs["belt_speed"]))], dtype=torch.float32)
        return torch.cat((self.state_normalizer.normalize(torch.from_numpy(joints)), speed))[None].to(self.device)

    def _prepare_v2_item(
        self, obs: dict[str, Any], conn: _ConnState | None
    ) -> tuple[np.ndarray, int, list[int], np.ndarray, float | None, torch.Tensor | None, bool]:
        ext_raw = obs.get("observation/exterior_image_1_left")
        wrist_raw = obs.get("observation/wrist_image_left")
        if not isinstance(ext_raw, np.ndarray) or not isinstance(wrist_raw, np.ndarray):
            raise ValueError("Missing exterior_image_1_left or wrist_image_left ndarray in observation")

        if ext_raw.ndim == 4:
            ext = ext_raw[-1]
            prev_ext_from_stack = ext_raw[0] if len(ext_raw) == 2 else ext_raw[max(0, len(ext_raw) - 1 - self.history_stride)]
        else:
            ext = ext_raw
            prev_ext_from_stack = None
        wrist = wrist_raw[-1] if wrist_raw.ndim == 4 else wrist_raw

        prompt = str(obs.get("prompt", ""))
        joints = self._raw_joints(obs)
        belt_speed_enc: float | None = None
        belt_speed_raw: float | None = None
        if self.speed_conditioned:
            if "belt_speed" not in obs:
                raise ValueError("This checkpoint needs belt_speed; run eval.py with --speed-token")
            belt_speed_raw = float(obs["belt_speed"])
            belt_speed_enc = encode_belt_speed(belt_speed_raw)

        reset_detected = False
        if conn is not None:
            reset_detected = (
                (conn.prev_prompt is not None and conn.prev_prompt != prompt)
                or (belt_speed_raw is not None and conn.prev_speed is not None and abs(belt_speed_raw - conn.prev_speed) > 1e-4)
                or (conn.prev_joints is not None and float(np.max(np.abs(joints[:7] - conn.prev_joints[:7]))) > 0.65)
            )
        if prev_ext_from_stack is not None:
            prev_ext = prev_ext_from_stack
        elif conn is not None and conn.prev_ext is not None:
            prev_ext = ext if reset_detected else conn.prev_ext
        else:
            prev_ext = ext

        has_motion = bool(self.history_frames >= 2 and not np.array_equal(ext, prev_ext))
        if conn is not None:
            if reset_detected or (conn.saw_motion and not has_motion):
                conn.ema_speed = None
                conn.saw_motion = False
            if prev_ext_from_stack is None:
                conn.prev_ext = np.array(ext, dtype=np.uint8, copy=True)
            conn.prev_joints = joints.copy()
            conn.prev_prompt = prompt
            conn.prev_speed = belt_speed_raw
        if self.history_frames >= 2:
            views_u8 = np.stack((ext, wrist, prev_ext), axis=0)
        else:
            views_u8 = np.stack((ext, wrist), axis=0)
        tid = self.resolve_task_id(prompt)
        ptoks = self._prompt_tokens(prompt)
        temb = self._resolve_text_embed(prompt, tid)
        return views_u8, tid, ptoks, joints, belt_speed_enc, temb, has_motion

    @torch.inference_mode()
    def infer_batch_v2(self, batch_items: list[tuple[dict[str, Any], _ConnState | None]]) -> list[dict[str, np.ndarray]]:
        """Execute a dynamic micro-batch of sweep_v2 requests in ONE GPU forward pass."""
        prepared = [self._prepare_v2_item(obs, conn) for obs, conn in batch_items]
        bsz = len(prepared)

        # If all items share identical H,W (always true in SWEEP-Bench), stack into one batched GPU transfer.
        target_size = (self.image_size, self.image_size)
        shapes = {p[0].shape for p in prepared}
        if len(shapes) == 1:
            views_np = np.ascontiguousarray(np.stack([p[0] for p in prepared], axis=0))  # (B, V, H, W, 3)
            views_u8 = torch.from_numpy(views_np).permute(0, 1, 4, 2, 3).to(self.device, non_blocking=True)
            views = preprocess_views_batch_gpu(views_u8, size=target_size)
        else:
            parts = []
            for p in prepared:
                v_u8 = torch.from_numpy(np.array(p[0], dtype=np.uint8, copy=True)).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
                parts.append(preprocess_views_batch_gpu(v_u8, size=target_size))
            views = torch.cat(parts, dim=0)

        task_id = torch.tensor([p[1] for p in prepared], dtype=torch.long, device=self.device)
        prompt_tokens = torch.tensor([p[2] for p in prepared], dtype=torch.long, device=self.device)
        joints_np = np.stack([p[3] for p in prepared], axis=0)  # (B, 8)
        assert self.state_normalizer is not None
        state_norm = self.state_normalizer.normalize(torch.from_numpy(joints_np)).to(self.device, non_blocking=True)
        belt_speed = (
            torch.tensor([[p[4]] for p in prepared], dtype=torch.float32, device=self.device)
            if self.speed_conditioned
            else None
        )
        text_embed = (
            torch.stack([p[5] for p in prepared], dim=0).to(self.device)
            if prepared[0][5] is not None
            else None
        )

        gen: torch.Generator | None = None
        if not self.deterministic:
            if bsz == 1 and batch_items[0][1] is not None:
                conn = batch_items[0][1]
                if conn.generator is None:
                    conn.generator = torch.Generator(device=self.device)
                    conn.generator.manual_seed(93001)
                gen = conn.generator
            else:
                gen = self._batch_generator

        with autocast(self.device):
            if self.arch == "sweep_v3" and self.predict_speed and not self.speed_conditioned:
                # Zero-Oracle Latent-Speed mode: predict speed from frozen V-JEPA 2 video latents + per-episode EMA.
                ext_layers, wrist_layers, prev_ext_layers = self.model._encode_views(views)
                v_raw = self.model.head.predict_speed_from_layers(ext_layers, motion_layers=prev_ext_layers).float().cpu().reshape(bsz).tolist()
                v_used: list[float] = []
                alpha = self.speed_ema_alpha
                for idx, (_, conn) in enumerate(batch_items):
                    raw_v = float(max(-1.3, min(1.3, v_raw[idx])))
                    has_motion = bool(prepared[idx][6])
                    if conn is not None and alpha > 0.0:
                        if has_motion:
                            conn.saw_motion = True
                            conn.ema_speed = raw_v if conn.ema_speed is None else ((1.0 - alpha) * conn.ema_speed + alpha * raw_v)
                        v_used.append(conn.ema_speed if conn.ema_speed is not None else raw_v)
                    else:
                        v_used.append(raw_v)
                pred_speed_t = torch.tensor(v_used, dtype=torch.float32, device=self.device).unsqueeze(-1)
                preds = self.model.head.sample_actions(
                    ext_layers,
                    wrist_layers,
                    task_id,
                    state_norm,
                    belt_speed=None,
                    prompt_tokens=prompt_tokens,
                    prev_ext_layers=prev_ext_layers,
                    text_embed=text_embed,
                    predicted_speed=pred_speed_t,
                    ode_steps=self.ode_steps,
                    generator=gen,
                    deterministic=self.deterministic,
                ).float().cpu()
            else:
                preds = self.model(
                    views,
                    task_id,
                    state_norm,
                    belt_speed=belt_speed,
                    prompt_tokens=prompt_tokens,
                    text_embed=text_embed,
                    ode_steps=self.ode_steps,
                    generator=gen,
                    deterministic=self.deterministic,
                ).float().cpu()

        actions_all = self.normalizer.unnormalize(preds)
        if self.delta_joints:
            actions_all[:, :, :7] = actions_all[:, :, :7] + torch.from_numpy(joints_np[:, None, :7])
        if not actions_all.isfinite().all():
            raise FloatingPointError("KineFlow-FAR produced nonfinite actions.")
        actions_np = actions_all.numpy().astype(np.float32, copy=False)
        return [{"actions": actions_np[i]} for i in range(bsz)]

    @torch.inference_mode()
    def infer_batch(self, batch_items: list[tuple[dict[str, Any], _ConnState | None]]) -> list[dict[str, np.ndarray]]:
        if self.is_kineflow:
            return self.infer_batch_v2(batch_items)
        return [self.infer(obs, conn=conn) for obs, conn in batch_items]

    @torch.inference_mode()
    def infer(self, obs: dict[str, Any], conn: _ConnState | None = None) -> dict[str, np.ndarray]:
        if self.is_kineflow:
            return self.infer_batch_v2([(obs, conn)])[0]
        ext = obs.get("observation/exterior_image_1_left")
        wrist = obs.get("observation/wrist_image_left")
        if not isinstance(ext, np.ndarray) or not isinstance(wrist, np.ndarray):
            raise ValueError("Missing exterior_image_1_left or wrist_image_left ndarray in observation")
        if ext.ndim == 4:
            ext = ext[-1]
        if wrist.ndim == 4:
            wrist = wrist[-1]
        prompt = str(obs.get("prompt", ""))
        task_id = torch.tensor([self.resolve_task_id(prompt)], dtype=torch.long, device=self.device)
        pixels = observation_images((ext, wrist), "SWEEP-Bench").to(self.device)
        with autocast(self.device):
            pred = self.model(pixels, task_id, self.state(obs))[0].float().cpu()
        actions = self.normalizer.unnormalize(pred)
        if not actions.isfinite().all():
            raise FloatingPointError("FAR produced nonfinite actions.")
        return {"actions": actions.numpy().astype(np.float32, copy=False)}


async def serve(
    policy: FARCheckpointPolicy,
    host: str,
    port: int,
    *,
    max_batch: int = 16,
    batch_wait_ms: float = 3.0,
) -> None:
    packer = Packer()
    meta_bytes = packer.pack(policy.metadata())
    queue: asyncio.Queue[tuple[dict[str, Any], _ConnState, asyncio.Future[dict[str, np.ndarray]]]] = asyncio.Queue()
    wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
    max_batch = max(1, int(max_batch))

    async def batch_worker() -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await queue.get()
            items = [first]
            if max_batch > 1 and wait_s > 0.0:
                deadline = time.monotonic() + wait_s
                while len(items) < max_batch:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    try:
                        items.append(await asyncio.wait_for(queue.get(), timeout=rem))
                    except asyncio.TimeoutError:
                        break
            else:
                while len(items) < max_batch and not queue.empty():
                    items.append(queue.get_nowait())

            req_pairs = [(obs, conn) for obs, conn, _ in items]
            try:
                results = await loop.run_in_executor(None, policy.infer_batch, req_pairs)
                for (_, _, fut), res in zip(items, results):
                    if not fut.done():
                        fut.set_result(res)
            except Exception as exc:
                for _, _, fut in items:
                    if not fut.done():
                        fut.set_exception(exc)

    async def handler(ws: _server.ServerConnection) -> None:
        conn = _ConnState()
        await ws.send(meta_bytes)
        loop = asyncio.get_running_loop()
        try:
            async for message in ws:
                if not isinstance(message, (bytes, bytearray)):
                    await ws.close(code=websockets.frames.CloseCode.PROTOCOL_ERROR, reason="Expected binary msgpack")
                    return
                obs = unpackb(message)
                fut: asyncio.Future[dict[str, np.ndarray]] = loop.create_future()
                queue.put_nowait((obs, conn, fut))
                result = await fut
                await ws.send(packer.pack(result))
        except websockets.exceptions.ConnectionClosed:
            return
        except Exception as exc:
            logging.exception("FAR policy server error")
            await ws.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason=str(exc)[:120])

    worker_task = asyncio.create_task(batch_worker())
    try:
        async with _server.serve(handler, host, port, max_size=None, compression=None):
            logging.info(
                "FAR SWEEP-Bench server listening on ws://%s:%d (arch=%s, max_batch=%d, batch_wait_ms=%.1f)",
                host, port, policy.arch, max_batch, batch_wait_ms,
            )
            await asyncio.Future()
    finally:
        worker_task.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a FAR checkpoint over SWEEP-Bench's WebSocket protocol.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint file (.pt) or run directory.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batch", type=int, default=16, help="Max dynamic micro-batch size across clients.")
    parser.add_argument("--batch-wait-ms", type=float, default=3.0, help="Coalescing window (ms) for dynamic batching.")
    parser.add_argument("--compile", action="store_true", help="Compile encoder & head with torch.compile(dynamic=True).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    policy = FARCheckpointPolicy(args.checkpoint, device=args.device, compile_model=args.compile)
    meta = policy.metadata()
    logging.info("arch=%s speed_conditioned=%s replan_every=%d exterior_history=%s",
                 policy.arch, meta["speed_conditioned"], policy.replan_steps, meta.get("exterior_history"))
    asyncio.run(serve(policy, args.host, args.port, max_batch=args.max_batch, batch_wait_ms=args.batch_wait_ms))


if __name__ == "__main__":
    main()
