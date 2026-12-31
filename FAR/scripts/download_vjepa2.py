#!/usr/bin/env python3
"""Download frozen V-JEPA 2 backbones (V-JEPA2-L or V-JEPA2-H) from Hugging Face into FAR/assets/encoders/."""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

from far.config import ROOT

REPOS = {
    "V-JEPA2-L": "facebook/vjepa2-vitl-fpc64-256",
    "V-JEPA2-H": "facebook/vjepa2-vith-fpc64-256",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public V-JEPA 2 backbones into FAR/assets/encoders/.")
    parser.add_argument("--backbone", choices=tuple(REPOS), default="V-JEPA2-L")
    parser.add_argument("--dest", type=Path, help="Optional destination override.")
    args = parser.parse_args()

    target = (args.dest or (ROOT / "assets" / "encoders" / args.backbone)).resolve()
    target.mkdir(parents=True, exist_ok=True)
    repo_id = REPOS[args.backbone]
    print(f"Downloading {args.backbone} ({repo_id}) -> {target}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        allow_patterns=["config.json", "model.safetensors", "video_preprocessor_config.json", "preprocessor_config.json"],
    )
    print(f"Ready: {target}", flush=True)


if __name__ == "__main__":
    main()
