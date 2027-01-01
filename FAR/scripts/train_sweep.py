#!/usr/bin/env python3
"""Train FAR (legacy or KineFlow-FAR sweep_v2) on SWEEP-Bench LeRobot datasets."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from far.config import BACKBONE_SPECS, BACKBONES, SWEEP_V2_MODEL, SWEEP_V3_MODEL, load_config, load_training_config
from far.encoders import FrozenEncoder
from far.model import FAR, masked_l1
from far.policy import autocast
from far.preprocessing import augment_views_gpu, preprocess_views_batch_gpu
from far.sweep_bench import EXPECTED_SCHEMA
from far.sweep_bench.dataset import SweepBenchDataset
from far.sweep_v2 import KineFlowFAR, encode_prompts_bert
from far.sweep_v3 import KineFlowFARv3
from far.training import run_on_primary
from far.utils import write_json


# The state branch starts at zero, while the rest of a fine-tuned legacy head only needs small corrections.
STATE_LR_SCALE = 10.0


class _CUDAPrefetcher:
    """Overlap H2D DMA transfers, GPU uint8->bf16 preprocessing, and coherent GPU augmentation with compute."""

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device,
        *,
        image_size: int = 224,
        aug_shift: int = 0,
        aug_jitter: float = 0.0,
    ) -> None:
        self.loader = loader
        self.device = device
        self.use_stream = device.type == "cuda"
        self.image_size = (int(image_size), int(image_size))
        self.aug_shift = int(aug_shift)
        self.aug_jitter = float(aug_jitter)

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        gpu_batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        if "views_u8" in gpu_batch:
            gpu_batch["views"] = preprocess_views_batch_gpu(gpu_batch.pop("views_u8"), size=self.image_size)
        if "views" in gpu_batch and (self.aug_shift > 0 or self.aug_jitter > 0.0):
            gpu_batch["views"] = augment_views_gpu(
                gpu_batch["views"],
                max_shift=self.aug_shift,
                brightness=self.aug_jitter,
                contrast=self.aug_jitter,
                saturation=self.aug_jitter,
            )
        return gpu_batch

    def __iter__(self):
        if not self.use_stream:
            for batch in self.loader:
                yield self._to_device(batch)
            return
        stream = torch.cuda.Stream(device=self.device)
        it = iter(self.loader)

        def _next():
            try:
                raw = next(it)
            except StopIteration:
                return None
            with torch.cuda.stream(stream):
                return self._to_device(raw)

        current = _next()
        while current is not None:
            torch.cuda.current_stream(self.device).wait_stream(stream)
            for tensor in current.values():
                tensor.record_stream(torch.cuda.current_stream(self.device))
            nxt = _next()
            yield current
            current = nxt


class DistributedWeightedSampler(Sampler[int]):
    """Deterministic per-epoch weighted sampler supporting both single-GPU and DDP."""

    def __init__(self, weights: torch.Tensor, num_replicas: int, rank: int, seed: int = 0) -> None:
        self.weights = weights.double()
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = math.ceil(len(self.weights) / num_replicas)
        self.total_size = self.num_samples * num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=gen).tolist()
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples


def learning_rate(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    warmup = min(1.0, step / max(1, warmup_steps))
    progress = max(0.0, (step - warmup_steps - 1) / max(1, total_steps - warmup_steps))
    return base_lr * warmup * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    averages = list(ema.parameters())
    torch._foreach_mul_(averages, decay)
    torch._foreach_add_(averages, list(model.parameters()), alpha=1 - decay)


def load_init(head: torch.nn.Module, path: Path) -> None:
    """Load a head to fine-tune; a legacy head trained without state keeps the new branch at its zero start."""
    result = head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True), strict=False)
    missing = [key for key in result.missing_keys if not key.startswith("predictor.state_embed.")]
    if missing or result.unexpected_keys:
        raise ValueError(f"{path} does not fit this head: missing {missing}, unexpected {result.unexpected_keys}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FAR on SWEEP-Bench LeRobot datasets.")
    parser.add_argument("--arch", choices=("legacy", "sweep_v2", "sweep_v3"), default="legacy")
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more LeRobot dataset roots.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Optional action-head checkpoint to fine-tune from.")
    parser.add_argument("--use-state", action="store_true",
                        help="Condition on joint state and belt speed (always on for sweep_v2).")
    parser.add_argument("--no-speed", action="store_true",
                        help="Disable oracle belt speed input (default for sweep_v3 Zero-Oracle mode).")
    parser.add_argument("--oracle-speed", action="store_true",
                        help="sweep_v3 only: feed ground-truth simulator belt speed (upper-bound ablation).")
    parser.add_argument("--no-predict-speed", action="store_true",
                        help="sweep_v3 only: disable LatentVelocityHead auxiliary speed prediction.")
    parser.add_argument("--speed-loss-weight", type=float, default=0.5,
                        help="sweep_v3 only: weight on LatentVelocityHead Smooth-L1 loss (default: 0.5).")
    parser.add_argument("--history-frames", type=int, choices=(1, 2),
                        help="sweep_v2 exterior history frames (default: 2 for sweep_v2, 1 for legacy).")
    parser.add_argument("--history-stride", type=int, default=4,
                        help="Frame gap between ext_{t-stride} and ext_t (default: 4 = 0.20s at 20Hz).")
    parser.add_argument("--history-drop-prob", type=float, default=0.05,
                        help="Probability of dropping prev exterior frame during training (sweep_v2).")
    parser.add_argument("--no-delta-joints", action="store_true",
                        help="sweep_v2 only: predict absolute joint positions instead of residual deltas.")
    parser.add_argument("--flow-samples", type=int, default=4,
                        help="sweep_v2 only: independent flow timesteps per context forward.")
    parser.add_argument("--ode-steps", type=int, default=8,
                        help="sweep_v2 only: default ODE denoising steps at inference.")
    parser.add_argument("--vel-loss-weight", type=float, default=0.2,
                        help="sweep_v2 only: auxiliary joint-velocity smoothness loss weight.")
    parser.add_argument("--no-detail-branch", action="store_true",
                        help="sweep_v2 only: disable trainable HighResDetailBranch CNN stem.")
    parser.add_argument("--text-encoder", default="google-bert/bert-base-uncased",
                        help="sweep_v2 only: local HF text encoder for pre-cached prompt embeddings, or 'none'.")
    parser.add_argument("--aug-shift", type=int,
                        help="sweep_v2 GPU random spatial shift in pixels (default: 6; 0 disables).")
    parser.add_argument("--aug-jitter", type=float,
                        help="sweep_v2 GPU brightness/contrast/saturation jitter (default: 0.15; 0 disables).")
    parser.add_argument("--balance-speed", action="store_true",
                        help="Balance sampling across belt speed buckets.")
    parser.add_argument("--speed-balance-power", type=float, default=0.0,
                        help="Additional episode-length exponent in speed_balance_weights (default: 0.0).")
    parser.add_argument("--norm-mode", choices=("meanstd", "bounds_99", "minmax", "identity"), default="meanstd")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--accumulate", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--replan-steps", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=93001)
    parser.add_argument("--log-every", type=int, default=50, help="Log the running loss every N optimizer updates.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the last finished epoch in --output/resume.pt, with the same arguments.")
    args = parser.parse_args()

    defaults = load_training_config("SWEEP-Bench")
    is_v2 = args.arch == "sweep_v2"
    is_v3 = args.arch == "sweep_v3"
    is_kineflow = is_v2 or is_v3
    if is_kineflow:
        args.use_state = True
    if is_v3:
        args.speed_conditioned = bool(args.oracle_speed and not args.no_speed)
        args.predict_speed = not args.no_predict_speed
    elif is_v2:
        args.speed_conditioned = not args.no_speed
        args.predict_speed = False
    else:
        args.speed_conditioned = bool(args.use_state)
        args.predict_speed = False
    args.history_frames = (2 if is_kineflow else 1) if args.history_frames is None else args.history_frames
    args.delta_joints = (not args.no_delta_joints) if is_kineflow else False
    args.detail_branch = (not args.no_detail_branch) if is_v2 else False
    if args.aug_shift is None:
        args.aug_shift = 6 if is_v2 else 0  # v3 disables spatial shifts to preserve 3D camera calibration.
    if args.aug_jitter is None:
        args.aug_jitter = 0.15 if is_v2 else 0.0  # Clean exact RGB for v3 (frozen V-JEPA 2 invariance).
    args.dropout = 0.0 if args.dropout is None else args.dropout
    args.weight_decay = 0.01 if args.weight_decay is None else args.weight_decay
    args.use_text_encoder = bool(is_kineflow and args.text_encoder and args.text_encoder.lower() != "none")
    args.epochs = (8 if is_v3 else defaults["epochs"]) if args.epochs is None else args.epochs
    args.lr = (1e-4 if is_kineflow else defaults["lr"]) if args.lr is None else args.lr
    args.warmup_steps = (500 if is_kineflow else 100) if args.warmup_steps is None else args.warmup_steps
    args.horizon = defaults["horizon"] if args.horizon is None else args.horizon
    args.replan_steps = (4 if is_kineflow else 8) if args.replan_steps is None else args.replan_steps

    world = int(os.environ.get("WORLD_SIZE", 1))
    microbatch = args.batch_size * world
    if args.accumulate is None:
        args.global_batch_size = defaults["global_batch_size"] if args.global_batch_size is None else args.global_batch_size
        if args.global_batch_size < microbatch or args.global_batch_size % microbatch:
            parser.error("Global batch size must be a positive multiple of --batch-size * WORLD_SIZE.")
        args.accumulate = args.global_batch_size // microbatch
    else:
        args.global_batch_size = microbatch * args.accumulate
    if args.replan_steps < 1 or args.replan_steps > args.horizon:
        parser.error("--replan-steps must be between 1 and --horizon.")
    args.output = args.output.resolve()
    return args


def save_epoch(head: torch.nn.Module, ema: torch.nn.Module, config: dict, sweep_meta: dict, output: Path, epoch: int) -> None:
    epoch_dir = output / f"epoch_{epoch:04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)  # A resumed run redoes an epoch cut off while saving.
    for name, module in (("model.pt", head), ("ema.pt", ema)):
        torch.save(module.state_dict(), epoch_dir / name)
    write_json(epoch_dir / "training_config.json", config)
    write_json(epoch_dir / "sweep_meta.json", sweep_meta)
    with TemporaryDirectory(prefix=".latest-", dir=output) as tmp:
        for name in ("model.pt", "ema.pt"):
            dst = Path(tmp) / name
            shutil.copyfile(epoch_dir / name, dst)
            dst.replace(output / name)


def save_resume(head: torch.nn.Module, ema: torch.nn.Module, optimizer: torch.optim.Optimizer, output: Path,
                epoch: int, step: int, run: dict) -> None:
    partial = output / "resume.pt.partial"
    torch.save({"model": head.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "run": run}, partial)
    partial.replace(output / "resume.pt")


def train(args: argparse.Namespace, device: torch.device, rank: int, world: int) -> None:
    is_v2 = args.arch == "sweep_v2"
    is_v3 = args.arch == "sweep_v3"
    is_kineflow = is_v2 or is_v3
    bb_spec = BACKBONE_SPECS.get(
        args.backbone, {"feature_dim": 1280, "feature_layers": 32, "image_size": 224, "grid_size": 16, "native_video": False}
    )
    image_size = int(bb_spec["image_size"]) if is_v3 else 224
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if is_kineflow:
        # Ampere/Ada TF32 + cuDNN autotuner give 2-4x faster FP32 projections and LayerNorm/SDPA paths.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    init_task_registry = None
    if args.init is not None and not args.resume:
        init_meta = Path(args.init).resolve().parent / "sweep_meta.json"
        if init_meta.is_file():
            init_task_registry = json.loads(init_meta.read_text(encoding="utf-8")).get("task_registry")

    dataset = SweepBenchDataset(
        args.data,
        horizon=args.horizon,
        norm_mode=args.norm_mode,
        task_registry=init_task_registry,
        max_episodes=args.max_episodes,
        use_state=args.use_state,
        dual_view=is_kineflow,
        raw_views=(is_kineflow and device.type == "cuda"),
        image_size=image_size,
        history_frames=args.history_frames if is_kineflow else 1,
        history_stride=args.history_stride,
        history_drop_prob=args.history_drop_prob if is_kineflow else 0.0,
        delta_joints=args.delta_joints,
        separate_speed=is_kineflow,
        include_prompt_tokens=is_kineflow,
        speed_conditioned=args.speed_conditioned,
        load_speed_target=bool(args.speed_conditioned or args.predict_speed),
    )

    bert_bundle = None
    text_embed_dim = 0
    if is_kineflow and args.use_text_encoder:
        ordered_prompts = [p for p, _ in sorted(dataset.task_registry.items(), key=lambda kv: kv[1])]
        bert_bundle = encode_prompts_bert(ordered_prompts, model_name=args.text_encoder, local_files_only=True)
        text_embed_dim = int(bert_bundle[0].shape[-1])

    config = load_config("SWEEP-Bench", args.backbone, checkpoint=(args.init if not is_kineflow else None))
    if is_v3:
        model_cfg = {
            **SWEEP_V3_MODEL,
            "feature_dim": int(bb_spec["feature_dim"]),
            "feature_layers": int(bb_spec["feature_layers"]),
            "image_size": image_size,
            "grid_size": int(bb_spec["grid_size"]),
            "native_video": bool(bb_spec["native_video"]),
            "horizon": args.horizon,
            "action_dim": dataset.action_dim,
            "state_dim": dataset.state_normalizer.action_dim,
            "num_tasks": len(dataset.task_registry),
            "dropout": args.dropout,
            "speed_conditioned": args.speed_conditioned,
            "predict_speed": args.predict_speed,
            "speed_loss_weight": args.speed_loss_weight,
            "history_frames": args.history_frames,
            "history_stride": args.history_stride,
            "delta_joints": args.delta_joints,
            "ode_steps": args.ode_steps,
            "flow_samples": args.flow_samples,
            "vel_loss_weight": args.vel_loss_weight,
            "prompt_vocab_size": int(SWEEP_V3_MODEL["prompt_vocab_size"]),
            "text_embed_dim": text_embed_dim,
        }
    elif is_v2:
        model_cfg = {
            **SWEEP_V2_MODEL,
            "feature_dim": int(bb_spec["feature_dim"]),
            "feature_layers": int(bb_spec["feature_layers"]),
            "horizon": args.horizon,
            "action_dim": dataset.action_dim,
            "state_dim": dataset.state_normalizer.action_dim,
            "num_tasks": len(dataset.task_registry),
            "dropout": args.dropout,
            "speed_conditioned": args.speed_conditioned,
            "predict_speed": args.predict_speed,
            "speed_loss_weight": args.speed_loss_weight,
            "history_frames": args.history_frames,
            "history_stride": args.history_stride,
            "delta_joints": args.delta_joints,
            "ode_steps": args.ode_steps,
            "flow_samples": args.flow_samples,
            "vel_loss_weight": args.vel_loss_weight,
            "detail_branch": args.detail_branch,
            "text_embed_dim": text_embed_dim,
        }
    else:
        model_cfg = {
            **config["model"],
            "horizon": args.horizon,
            "action_dim": dataset.action_dim,
            "num_tasks": len(dataset.task_registry),
        }
        if args.use_state:
            model_cfg["state_dim"] = dataset.state_normalizer.action_dim + 1  # The belt speed is the last value.
        else:
            model_cfg.pop("state_dim", None)

    config = {
        **config,
        "replan_steps": args.replan_steps,
        "model": model_cfg,
    }
    sweep_meta: dict = {
        "bench_schema": EXPECTED_SCHEMA,
        "arch": args.arch,
        "task_registry": dataset.task_registry,
        "normalization": {
            "mode": args.norm_mode,
            "artifact": dataset.normalizer.artifact,
        },
    }
    if args.init is not None:
        sweep_meta["init"] = str(args.init.resolve())
    if is_kineflow and args.use_text_encoder:
        sweep_meta["text_encoder"] = args.text_encoder
    if args.use_state:
        sweep_meta["state_normalization"] = dataset.state_normalizer.artifact

    def prepare_output() -> None:
        if args.resume:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise FileExistsError(f"Use a new or empty output directory: {args.output}")
        write_json(args.output / "training_config.json", config)
        write_json(args.output / "sweep_meta.json", sweep_meta)

    run_on_primary(prepare_output, rank, world, device)

    encoder = FrozenEncoder(config)
    if is_v3:
        model: torch.nn.Module = KineFlowFARv3(encoder, config["model"])
    elif is_v2:
        model = KineFlowFAR(encoder, config["model"])
    else:
        model = FAR(encoder, config["model"])
    if is_kineflow and bert_bundle is not None:
        model.head.prompt_encoder.set_text_embeddings(*bert_bundle)
    if args.init and not args.resume:
        load_init(model.head, args.init)
    model.to(device).train()
    if is_kineflow:
        model.head.gradient_checkpointing = args.gradient_checkpointing
    else:
        model.head.predictor.transformer.gradient_checkpointing = args.gradient_checkpointing
    ema = deepcopy(model.head).eval().requires_grad_(False)
    if device.type == "cuda":
        model.head.compile()

    if is_kineflow:
        # Exclude 1D norms/biases, embeddings, layer_logits, and learned queries from weight decay.
        decay_params, no_decay_params = [], []
        for name, param in model.head.named_parameters():
            if (
                param.ndim < 2
                or "embed" in name
                or "layer_logits" in name
                or "queries" in name
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        groups, scales = [], []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": args.weight_decay})
            scales.append(1.0)
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
            scales.append(1.0)
    else:
        branch, rest = [], []
        for name, parameter in model.head.named_parameters():
            (branch if name.startswith("predictor.state_embed.") else rest).append(parameter)
        groups, scales = [{"params": rest}], [1.0]
        if branch:
            groups.append({"params": branch})
            scales.append(STATE_LR_SCALE if args.init else 1.0)
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95), fused=device.type == "cuda")

    if args.balance_speed:
        weights = dataset.speed_balance_weights(power=args.speed_balance_power)
        sampler = DistributedWeightedSampler(weights, num_replicas=world, rank=rank, seed=args.seed)
    else:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
        "drop_last": is_kineflow,  # Static batch shape avoids torch.compile recompilation on the final partial batch.
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = 4 if is_kineflow else 2
    loader = DataLoader(dataset, **loader_kwargs)
    network = (
        DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else model
    )
    effective_samples = len(loader) * args.batch_size if is_kineflow else len(sampler)
    total_updates = math.ceil(len(loader) / args.accumulate) * args.epochs

    # Everything that fixes the architecture, data order, and learning rate schedule.
    run = {
        "arch": args.arch,
        "backbone": args.backbone,
        "use_state": args.use_state,
        "speed_conditioned": args.speed_conditioned,
        "predict_speed": args.predict_speed,
        "speed_loss_weight": args.speed_loss_weight if is_v3 else 0.0,
        "history_frames": args.history_frames,
        "history_stride": args.history_stride,
        "delta_joints": args.delta_joints,
        "detail_branch": args.detail_branch,
        "text_embed_dim": text_embed_dim,
        "aug_shift": args.aug_shift,
        "aug_jitter": args.aug_jitter,
        "dropout": args.dropout,
        "balance_speed": args.balance_speed,
        "speed_balance_power": args.speed_balance_power,
        "norm_mode": args.norm_mode,
        "horizon": args.horizon,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "global_batch_size": args.global_batch_size,
        "world": world,
        "epochs": args.epochs,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
        "frames": len(dataset),
    }
    step = first_epoch = 0
    if args.resume:
        state = torch.load(args.output / "resume.pt", map_location="cpu", weights_only=True)
        saved_run = state["run"]
        # Allow resuming legacy runs saved before the expanded run-key set.
        if all(saved_run.get(k) == run.get(k) for k in saved_run):
            pass
        else:
            raise ValueError(f"--resume needs the original run settings {saved_run}, got {run}")
        model.head.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, step = state["epoch"], state["step"]
        del state
        if rank == 0:
            print(json.dumps({"resumed_after_epoch": first_epoch, "step": step}), flush=True)

    if rank == 0:
        n_params = sum(p.numel() for p in model.head.parameters())
        print(json.dumps({"arch": args.arch, "backbone": args.backbone, "head_params_m": round(n_params / 1e6, 2),
                          "image_size": image_size, "native_video": bool(model_cfg.get("native_video", False)),
                          "tasks": len(dataset.task_registry), "frames": len(dataset),
                          "balance_speed": args.balance_speed, "speed_balance_power": args.speed_balance_power,
                          "delta_joints": args.delta_joints, "detail_branch": args.detail_branch,
                          "speed_conditioned": args.speed_conditioned, "predict_speed": args.predict_speed,
                          "text_embed_dim": text_embed_dim, "dropout": args.dropout, "weight_decay": args.weight_decay,
                          "aug_shift": args.aug_shift, "aug_jitter": args.aug_jitter,
                          "history_frames": args.history_frames, "replan_steps": args.replan_steps}), flush=True)

    lr = args.lr
    for epoch in range(first_epoch, args.epochs):
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros(2, device=device)
        logged, logged_at = running.clone(), time.monotonic()
        prefetcher = _CUDAPrefetcher(
            loader, device, image_size=image_size, aug_shift=args.aug_shift, aug_jitter=args.aug_jitter
        )
        for batch_index, batch in enumerate(prefetcher):
            bsz = len(batch["task_id"])
            group_start = (batch_index // args.accumulate) * args.accumulate
            group_examples = min(args.accumulate * args.batch_size, effective_samples - group_start * args.batch_size)
            update = (batch_index + 1) % args.accumulate == 0 or batch_index + 1 == len(loader)
            sync = network.no_sync() if world > 1 and not update else nullcontext()
            with sync, autocast(device):
                if is_v3:
                    loss = network(
                        batch["views"],
                        batch["task_id"],
                        batch["state"],
                        actions=batch["actions"],
                        valid=batch["valid"],
                        belt_speed=batch.get("belt_speed"),
                        prompt_tokens=batch.get("prompt_tokens"),
                        has_prev=batch.get("has_prev"),
                    )
                elif is_v2:
                    loss = network(
                        batch["views"],
                        batch["task_id"],
                        batch["state"],
                        actions=batch["actions"],
                        valid=batch["valid"],
                        belt_speed=batch.get("belt_speed"),
                        prompt_tokens=batch.get("prompt_tokens"),
                    )
                else:
                    pred = network(batch["images"], batch["task_id"], batch.get("state"))
                    loss = masked_l1(pred, batch["actions"], batch["valid"])
                (loss * bsz / group_examples).backward()
            running[0] += loss.detach() * bsz
            running[1] += bsz
            if update:
                step += 1
                lr = learning_rate(step, total_updates, args.lr, args.warmup_steps)
                for group, scale in zip(optimizer.param_groups, scales):
                    group["lr"] = lr * scale
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), args.clip_grad, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema, model.head, args.ema)
                if rank == 0 and step % args.log_every == 0:
                    window, now = running - logged, time.monotonic()
                    rec = {
                        "step": step,
                        "total_steps": total_updates,
                        "loss": round(float(window[0] / window[1]), 5),
                        "lr": lr,
                        "samples_per_s": round(float(window[1]) * world / (now - logged_at), 1),
                    }
                    sp_mae = getattr(model.head, "_last_speed_mae_cms", None)
                    if sp_mae is not None:
                        rec["speed_mae_cms"] = round(float(sp_mae.item()), 2)
                    print(json.dumps(rec), flush=True)
                    logged, logged_at = running.clone(), now
        if world > 1:
            dist.all_reduce(running)
        if rank == 0:
            print(json.dumps({"epoch": epoch + 1, "step": step, "loss": float(running[0] / running[1]), "lr": lr}), flush=True)
        run_on_primary(lambda: save_epoch(model.head, ema, config, sweep_meta, args.output, epoch + 1), rank, world, device)
        run_on_primary(lambda: save_resume(model.head, ema, optimizer, args.output, epoch + 1, step, run), rank, world, device)


def main() -> None:
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(days=7))
    try:
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        train(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
