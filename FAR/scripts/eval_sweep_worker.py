#!/usr/bin/env python3
"""Persistent SWEEP-Bench evaluation worker for FAR with atomic cross-GPU lock stealing.

Run under `$SWEEP_BENCH_DIR/.venv/bin/python` from `$SWEEP_BENCH_DIR` so heavy imports
(`torch`, `sapien`, `mani_skill`) and 185-background pool resolution happen ONCE per worker
instead of once per cell (~5+ hours saved across 1,040 cells).
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import socket
import time
import traceback

import torch
from sweep_bench.assets.table_materials import cache_problems, default_cache_dir, load_manifest
from sweep_bench.evaluation import evaluate
from sweep_bench.policies.episode_speed import episode_belt_speed
from sweep_bench.policies.far import FARPolicy
from sweep_bench.policies.prompts import episode_prompt
from sweep_bench.tasks.conveyor_base.on_belt import FIXED_TOL_SPEED_ENV
from sweep_bench.tasks.conveyor_base.placements import resolve_background_pool
from sweep_bench.tasks.registry import build_randomization_config, get_task

torch.set_num_threads(1)


def _cell_done(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    try:
        return "exec=" in log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def _try_claim(lock_path: Path, *, stale_seconds: float = 7200.0) -> bool:
    """Atomically claim a cell lockfile; automatically reclaim locks from dead local PIDs or stale runs."""
    payload = f"{socket.gethostname()}:{os.getpid()}:{time.time():.0f}\n"
    for _ in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            try:
                st = lock_path.stat()
                age = time.time() - st.st_mtime
                stale = age > stale_seconds
                if not stale:
                    txt = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
                    parts = txt.split(":")
                    if len(parts) >= 2 and parts[0] == socket.gethostname():
                        pid = int(parts[1])
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            stale = True
                        except PermissionError:
                            stale = False
                if stale:
                    with contextlib.suppress(FileNotFoundError):
                        lock_path.unlink()
                    continue
            except Exception:
                pass
            return False
    return False


def _format_cell_log(
    metrics: dict,
    *,
    num_episodes: int,
    exec_mode: str,
    true_speeds: list[float],
    speed_conditioned: bool,
    background_pool: object,
) -> str:
    lines = [
        f"success_rate: {metrics['success_rate']:.3f}  ({num_episodes} eps, policy=far)",
        f"record_contact: {'on' if metrics['record_contact'] else 'off'}",
    ]
    tolerance_speed = os.environ.get(FIXED_TOL_SPEED_ENV)
    lines.append(f"fixed_tol_speed: {json.dumps(float(tolerance_speed) if tolerance_speed else None)}")
    if speed_conditioned:
        true = true_speeds[:num_episodes]
        lines.append(f"speed_token: {json.dumps({'true': true, 'told': true})}")
    if background_pool is not None:
        lines.append(f"background_pool: {json.dumps([list(b) for b in background_pool])}")
        lines.append(f"episode_backgrounds: {json.dumps([list(b) for b in metrics['episode_backgrounds']])}")
    for episode in metrics["episodes"]:
        lines.append(f"episode: {json.dumps({**episode, 'background': list(episode['background'])})}")
    lat = metrics.get("mean_inference_latency_s")
    if lat is not None:
        hold_frac = metrics.get("hold_fraction")
        hold_frac_str = f"{hold_frac:.3f}" if hold_frac is not None else "n/a"
        lines.append(
            f"  exec={exec_mode}  inference_latency: {lat * 1000:.0f} ms/call  "
            f"hold_steps/ep: {metrics['mean_hold_steps']:.1f}  hold_fraction: {hold_frac_str}  "
            f"inferences/ep: {metrics['mean_inferences_per_episode']:.1f}"
        )
    else:
        lines.append(f"  exec={exec_mode}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent FAR SWEEP-Bench worker with atomic lock stealing.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--exec-mode", default="sync")
    parser.add_argument("--background-pool", default="outputs/sweep/bg_rc_rcasa.json")
    parser.add_argument("--speed-token", action="store_true")
    parser.add_argument("--worker-label", default="w0")
    args = parser.parse_args()

    problems = [p for m in load_manifest().materials for p in cache_problems(m, default_cache_dir())]
    if problems:
        raise SystemExit(
            f"table material cache missing {len(problems)} file(s), e.g. {problems[0]}. "
            "Run `python scripts/fetch_table_materials.py`."
        )

    background_pool = (
        None if args.background_pool == "none" else resolve_background_pool(args.background_pool)
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Reuse ONE persistent WebSocket policy client per worker across all claimed cells.
    policy = FARPolicy(host=args.host, port=args.port, prompt="")
    if args.speed_token and policy.server_speed_conditioned is False:
        raise RuntimeError("--speed-token passed but server declared speed_conditioned=False")
    if not args.speed_token and policy.server_speed_conditioned is True:
        raise RuntimeError("Server declared speed_conditioned=True; pass --speed-token")

    completed = 0
    failed = 0
    try:
        for item in manifest:
            task_id = str(item["task_id"])
            speed = float(item["speed"])
            log_path = Path(str(item["log_path"]))
            cell = str(item["cell"])

            if _cell_done(log_path):
                continue

            lock_path = Path(f"{log_path}.lock")
            if not _try_claim(lock_path):
                continue

            try:
                if _cell_done(log_path):
                    continue

                t0 = time.perf_counter()
                env_cls = get_task(task_id).env_cls
                rcfg = build_randomization_config(env_cls, True)
                rcfg.speed_range = (speed, speed)
                fruits = env_cls.SUPPORTED_FRUITS if env_cls.SUPPORTED_FRUITS else None
                objects = tuple(spec.id for spec in env_cls.OBJECT_CATALOG) if env_cls.OBJECT_CATALOG else None
                default_prompt = str(getattr(env_cls, "default_prompt", "") or "")
                policy.prompt = default_prompt
                policy.reset()
                true_speeds: list[float] = []

                def on_episode_start(
                    pol: FARPolicy,
                    env: object,
                    _speeds: list[float] = true_speeds,
                    _send_speed: bool = args.speed_token,
                ) -> None:
                    p = episode_prompt("far", env)
                    if p is not None:
                        pol.prompt = p
                    elif getattr(env.unwrapped, "prompt", None):
                        pol.prompt = str(env.unwrapped.prompt)
                    if _send_speed:
                        true = episode_belt_speed(env)
                        _speeds.append(true)
                        pol.belt_speed = true

                metrics = evaluate(
                    policy,
                    task_id=task_id,
                    robot="panda_wristcam",
                    num_envs=1,
                    num_episodes=args.num_episodes,
                    exec_mode=args.exec_mode,
                    inference_latency=None,
                    prompt=None,
                    control_mode=None,
                    randomization=rcfg,
                    fruits=fruits,
                    objects=objects,
                    scene_style=None,
                    scene_idx=0,
                    platform_style="table",
                    background_pool=background_pool,
                    on_episode_start=on_episode_start,
                    video_dir=None,
                    seed=args.seed,
                    record_contact=False,
                    episode_start=0,
                )

                text = _format_cell_log(
                    metrics,
                    num_episodes=args.num_episodes,
                    exec_mode=args.exec_mode,
                    true_speeds=true_speeds,
                    speed_conditioned=args.speed_token,
                    background_pool=background_pool,
                )
                tmp_path = Path(f"{log_path}.tmp.{os.getpid()}")
                tmp_path.write_text(text, encoding="utf-8")
                os.replace(tmp_path, log_path)

                elapsed = time.perf_counter() - t0
                succ = sum(1 for ep in metrics["episodes"] if ep.get("success"))
                lat_ms = (metrics.get("mean_inference_latency_s") or 0.0) * 1000.0
                now = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(
                    f"{now} [{args.worker_label}] {cell} exit 0, {succ}/{args.num_episodes} successes "
                    f"({elapsed:.1f}s, {lat_ms:.0f}ms/call)",
                    flush=True,
                )
                completed += 1
                gc.collect()
            except Exception:
                failed += 1
                now = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(f"{now} [{args.worker_label}] {cell} FAILED:\n{traceback.format_exc()}", flush=True)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    lock_path.unlink()
    finally:
        ws = getattr(getattr(policy, "_client", None), "_ws", None)
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()

    print(f"[{args.worker_label}] Finished: completed={completed}, failed={failed}", flush=True)
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
