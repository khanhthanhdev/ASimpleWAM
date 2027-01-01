"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Resolve FAR configuration paths and shared command line arguments.
"""


import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resource_root(root=ROOT):
    """Shared benchmark resources live beside the FAR project directory."""
    return Path(root).resolve().parent


RESOURCE_ROOT = resource_root()
ENCODERS = {
    "I-JEPA-H": "ijepa_h_control",
    "V-JEPA2-L": "vjepa2_l",
    "V-JEPA2-H": "vjepa2_h",
    "DINOv3-H": "dinov3_h",
    "DINOv3-7B": "dinov3_7b",
    "Wan2.2I2V": "wan2_2_5b_i2v_vae",
    "MiniMaxH3FL2VA": "minimax_h3_base_i2v_vae",
    "FLUX2Klein": "flux2_klein_4b_vae",
}
VIDEO_BACKBONES = ("V-JEPA2-L", "V-JEPA2-H")
BACKBONE_SPECS = {
    "I-JEPA-H": {"feature_dim": 1280, "feature_layers": 32, "image_size": 224, "grid_size": 16, "native_video": False},
    "V-JEPA2-L": {"feature_dim": 1024, "feature_layers": 24, "image_size": 256, "grid_size": 16, "native_video": True},
    "V-JEPA2-H": {"feature_dim": 1280, "feature_layers": 32, "image_size": 256, "grid_size": 16, "native_video": True},
    "DINOv3-H": {"feature_dim": 1280, "feature_layers": 32, "image_size": 256, "grid_size": 16, "native_video": False},
}
BACKBONES = tuple(ENCODERS)
BENCHMARKS = ("LIBERO", "RoboTwin2.0", "SWEEP-Bench")
MODEL = {
    "width": 1280, "mlp_dim": 5120, "depth": 12, "heads": 20, "head_dim": 64,
    "feature_layers": 32, "final_layer_weight": 0.7, "grid_size": 16,
}
SWEEP_V2_MODEL = {
    "arch": "sweep_v2",
    "feature_dim": 1280,
    "feature_layers": 32,
    "final_layer_weight": 0.7,
    "grid_size": 16,
    "ctx_width": 1024,
    "ctx_depth": 4,
    "ctx_heads": 16,
    "ctx_mlp_dim": 2752,
    "act_width": 768,
    "act_depth": 8,
    "act_heads": 12,
    "act_mlp_dim": 2048,
    "horizon": 16,
    "action_dim": 8,
    "state_dim": 8,
    "num_tasks": 80,
    "dropout": 0.0,
    "speed_conditioned": True,
    "history_frames": 2,
    "history_stride": 4,
    "delta_joints": True,
    "dt": 0.05,
    "ode_steps": 8,
    "flow_samples": 4,
    "vel_loss_weight": 0.2,
    "prompt_vocab_size": 4096,
    "detail_branch": True,
    "text_embed_dim": 768,
}
SWEEP_V3_MODEL = {
    "arch": "sweep_v3",
    "feature_dim": 1024,
    "feature_layers": 24,
    "final_layer_weight": 0.7,
    "image_size": 256,
    "grid_size": 16,
    "native_video": True,
    "ctx_width": 1024,
    "ctx_depth": 4,
    "ctx_heads": 16,
    "ctx_mlp_dim": 2752,
    "act_width": 768,
    "act_depth": 8,
    "act_heads": 12,
    "act_mlp_dim": 2048,
    "horizon": 16,
    "action_dim": 8,
    "state_dim": 8,
    "num_tasks": 80,
    "dropout": 0.0,
    "speed_conditioned": False,
    "predict_speed": True,
    "speed_loss_weight": 0.5,
    "history_frames": 2,
    "history_stride": 4,
    "delta_joints": True,
    "dt": 0.05,
    "ode_steps": 8,
    "flow_samples": 4,
    "vel_loss_weight": 0.2,
    "prompt_vocab_size": 4096,
    "text_embed_dim": 768,
}


def load_config(benchmark, backbone, root=ROOT, checkpoint=None):
    """Resolve local assets, using a custom checkpoint's saved model architecture."""
    root = Path(root).resolve()
    if benchmark not in BENCHMARKS or backbone not in BACKBONES:
        raise ValueError(f"Unknown benchmark/backbone combination: {benchmark} / {backbone}")
    resources = resource_root(root)
    encoder = ENCODERS[backbone]
    if benchmark == "SWEEP-Bench":
        config = {
            "benchmark": benchmark,
            "backbone": backbone,
            "encoder": encoder,
            "checkpoint": str(root / "ckpts" / benchmark / f"{backbone}.pt"),
            "encoder_path": str(root / "assets/encoders" / backbone),
            "maps_directory": str(root / "assets/fixed_maps" / ("ijepa_h" if backbone == "I-JEPA-H" else encoder)),
            "statistics": str(resources / "configs/stats/sweep_bench.json"),
            "replan_steps": 8,
            "model": {
                **MODEL,
                "horizon": 16,
                "action_dim": 8,
                "num_tasks": 80,
                "dropout": 0.0,
            },
        }
    else:
        libero = benchmark == "LIBERO"
        name = "libero" if libero else "robotwin"
        dropout = (0.0 if backbone == "I-JEPA-H" else 0.1 if backbone == "Wan2.2I2V" else 0.05) if libero else 0.0
        config = {
            "benchmark": benchmark,
            "backbone": backbone,
            "encoder": encoder,
            "checkpoint": str(root / "ckpts" / benchmark / f"{backbone}.pt"),
            "encoder_path": str(root / "assets/encoders" / backbone),
            "maps_directory": str(root / "assets/fixed_maps" / ("ijepa_h" if backbone == "I-JEPA-H" else encoder)),
            "statistics": str(resources / "configs/stats" / ("libero_far.json" if libero else "robotwin.json")),
            "cases": str(resources / "assets" / benchmark / "cases" / f"{name}_cases.json.gz"),
            "replan_steps": 10 if libero else 24,
            "model": {
                **MODEL,
                "horizon": (10 if backbone == "DINOv3-H" else 16) if libero else 32,
                "action_dim": 7 if libero else 14,
                "num_tasks": 40 if libero else 50,
                "dropout": dropout,
            },
        }
    if backbone in ("Wan2.2I2V", "MiniMaxH3FL2VA"):
        config["single_frame_conv2d"] = True
    if checkpoint is not None:
        metadata = Path(checkpoint).resolve().parent / "training_config.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            if saved.get("benchmark") != benchmark or saved.get("backbone") != backbone:
                raise ValueError("Training checkpoint configuration uses a different benchmark or backbone.")
            config["model"] = saved["model"]
    return config


def load_training_config(benchmark):
    """Read the paper's benchmark-specific training defaults."""
    config = json.loads((RESOURCE_ROOT / "configs/training/far.json").read_text())
    return {"epochs": config["epochs"], **config["benchmarks"][benchmark]}


def add_policy_arguments(parser):
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Override the released action-head weights.")
    parser.add_argument("--device", default="cuda")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="List FAR backbones or validate a benchmark/backbone pair.")
    parser.add_argument("--list-backbones", action="store_true")
    parser.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--backbone", choices=BACKBONES)
    args = parser.parse_args()
    if args.list_backbones:
        print("\n".join(sorted(BACKBONES)))
    elif args.benchmark is not None and args.backbone is not None:
        load_config(args.benchmark, args.backbone)
    else:
        parser.error("Specify --list-backbones or both --benchmark and --backbone.")
