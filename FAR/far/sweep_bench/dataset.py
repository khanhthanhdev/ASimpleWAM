"""SWEEP-Bench LeRobot (v2.1 parquet & v3.0 AV1/MP4 video) dataset adapter for FAR."""

from __future__ import annotations

import io
import json
import logging
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from far.preprocessing import preprocess, preprocess_views
from far.sweep_v2 import MAX_PROMPT_TOKENS, PROMPT_VOCAB_SIZE, tokenize_prompt
from . import EXTERIOR_COL, SPEED_COL, STATE_COL, V3_EXTERIOR_KEY, V3_WRIST_KEY, WRIST_COL
from .normalizer import SweepNormalizer, compute_norm_stats


@dataclass(frozen=True)
class EpisodeRecord:
    parquet_path: Path
    episode_index: int
    length: int
    task_prompt: str
    task_id: int
    format_version: str = "v2.1"
    row_offset: int = 0
    fps: int = 20
    ext_video_path: Path | None = None
    ext_from_frame: int = 0
    wrist_video_path: Path | None = None
    wrist_from_frame: int = 0


def _decode_rgb_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _load_v2_task_map(root: Path) -> dict[int, str]:
    tasks_path = root / "meta" / "tasks.jsonl"
    mapping: dict[int, str] = {}
    if tasks_path.is_file():
        for line in tasks_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            mapping[int(row["task_index"])] = str(row["task"])
    return mapping


def _scan_v2_root(root: Path, info: dict[str, Any], *, max_remaining: int | None) -> list[dict[str, Any]]:
    task_map = _load_v2_task_map(root)
    ep_path = root / "meta" / "episodes.jsonl"
    data_tpl = str(info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"))
    chunks_size = int(info.get("chunks_size", 1000))
    rows: list[dict[str, Any]] = []
    if not ep_path.is_file():
        raise FileNotFoundError(f"Missing {ep_path} in LeRobot v2.1 dataset at {root}")
    for line in ep_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if max_remaining is not None and len(rows) >= max_remaining:
            break
        ep = json.loads(line)
        ep_idx = int(ep["episode_index"])
        chunk_idx = ep_idx // chunks_size
        pq_path = root / data_tpl.format(episode_chunk=chunk_idx, episode_index=ep_idx)
        tasks = ep.get("tasks") or []
        if tasks:
            prompt = str(tasks[0])
        elif "task_index" in ep and int(ep["task_index"]) in task_map:
            prompt = task_map[int(ep["task_index"])]
        else:
            prompt = ""
        rows.append(
            {
                "parquet_path": pq_path,
                "episode_index": ep_idx,
                "length": int(ep["length"]),
                "task_prompt": prompt,
                "format_version": "v2.1",
            }
        )
    return rows


def _scan_v3_root(root: Path, info: dict[str, Any], *, max_remaining: int | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    features = info.get("features") or {}
    for req_key in (V3_EXTERIOR_KEY, V3_WRIST_KEY, "action"):
        if req_key not in features:
            raise ValueError(f"LeRobot v3.0 dataset at {root} missing required feature {req_key!r}")
    fps = int(round(float(info.get("fps", 20))))
    data_tpl = str(info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"))
    video_tpl = str(info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"))
    ep_meta_files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not ep_meta_files:
        raise FileNotFoundError(f"LeRobot v3.0 episode metadata missing under {root / 'meta' / 'episodes'}")

    ext_c_col = f"videos/{V3_EXTERIOR_KEY}/chunk_index"
    ext_f_col = f"videos/{V3_EXTERIOR_KEY}/file_index"
    ext_t_col = f"videos/{V3_EXTERIOR_KEY}/from_timestamp"
    wri_c_col = f"videos/{V3_WRIST_KEY}/chunk_index"
    wri_f_col = f"videos/{V3_WRIST_KEY}/file_index"
    wri_t_col = f"videos/{V3_WRIST_KEY}/from_timestamp"

    all_rows: list[dict[str, Any]] = []
    file_min_global: dict[tuple[int, int], int] = {}
    for mf in ep_meta_files:
        cols = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            ext_c_col,
            ext_f_col,
            ext_t_col,
            wri_c_col,
            wri_f_col,
            wri_t_col,
        ]
        table = pq.read_table(mf, columns=cols)
        py = table.to_pydict()
        for i in range(table.num_rows):
            d_chunk = int(py["data/chunk_index"][i])
            d_file = int(py["data/file_index"][i])
            g_from = int(py["dataset_from_index"][i])
            key = (d_chunk, d_file)
            if key not in file_min_global or g_from < file_min_global[key]:
                file_min_global[key] = g_from
            tasks_val = py["tasks"][i]
            prompt = str(tasks_val[0]) if isinstance(tasks_val, (list, tuple)) and tasks_val else str(tasks_val or "")
            all_rows.append(
                {
                    "data_key": key,
                    "g_from": g_from,
                    "episode_index": int(py["episode_index"][i]),
                    "length": int(py["length"][i]),
                    "task_prompt": prompt,
                    "fps": fps,
                    "ext_video_path": root
                    / video_tpl.format(
                        video_key=V3_EXTERIOR_KEY,
                        chunk_index=int(py[ext_c_col][i]),
                        file_index=int(py[ext_f_col][i]),
                    ),
                    "ext_from_frame": int(round(float(py[ext_t_col][i]) * fps)),
                    "wrist_video_path": root
                    / video_tpl.format(
                        video_key=V3_WRIST_KEY,
                        chunk_index=int(py[wri_c_col][i]),
                        file_index=int(py[wri_f_col][i]),
                    ),
                    "wrist_from_frame": int(round(float(py[wri_t_col][i]) * fps)),
                    "format_version": "v3.0",
                }
            )
    if max_remaining is not None:
        all_rows = all_rows[:max_remaining]
    for row in all_rows:
        d_chunk, d_file = row.pop("data_key")
        g_from = row.pop("g_from")
        row["parquet_path"] = root / data_tpl.format(chunk_index=d_chunk, file_index=d_file)
        row["row_offset"] = g_from - file_min_global[(d_chunk, d_file)]
    return all_rows


def scan_sweep_roots(data_roots: Sequence[str | Path], max_episodes: int | None = None) -> list[dict[str, Any]]:
    raw_rows: list[dict[str, Any]] = []
    for root_raw in data_roots:
        root = Path(root_raw).resolve()
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Expected LeRobot dataset metadata at {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        version = str(info.get("codebase_version", "v2.1"))
        remaining = None if max_episodes is None else max(0, max_episodes - len(raw_rows))
        if remaining == 0:
            break
        if version.startswith("v3"):
            raw_rows.extend(_scan_v3_root(root, info, max_remaining=remaining))
        else:
            raw_rows.extend(_scan_v2_root(root, info, max_remaining=remaining))
    if not raw_rows:
        raise ValueError(f"No episodes found in data roots: {list(data_roots)}")
    return raw_rows


def build_task_registry(raw_rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    names = sorted({str(r["task_prompt"]) for r in raw_rows})
    return {name: idx for idx, name in enumerate(names)}


def _arrow_column_to_f32(column: Any) -> np.ndarray:
    """Fast conversion of a PyArrow FixedSizeList/List/numeric column to float32 numpy array."""
    import pyarrow as pa

    arr = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    if pa.types.is_fixed_size_list(arr.type):
        return arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False).reshape(len(arr), arr.type.list_size)
    return np.asarray(arr.to_pylist(), dtype=np.float32)


class _VideoReader:
    """Random-access PyAV frame reader that keeps recently used videos open."""

    def __init__(self, max_videos: int = 64) -> None:
        self._max = max_videos
        self._open: OrderedDict[Path, Any] = OrderedDict()

    def close(self) -> None:
        while self._open:
            _, container = self._open.popitem(last=False)
            try:
                container.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def get_frame(self, path: Path, index: int) -> np.ndarray:
        """Decode frame `index` of the file, or its last frame when the video is shorter."""
        index = max(0, int(index))
        if path not in self._open:
            import av

            container = av.open(str(path))
            container.streams.video[0].codec_context.thread_count = 1
            self._open[path] = container
            if len(self._open) > self._max:
                self._open.popitem(last=False)[1].close()
        self._open.move_to_end(path)
        container = self._open[path]
        stream = container.streams.video[0]
        start_time = int(stream.start_time or 0)
        ticks_per_frame = 1.0 / float(stream.average_rate * stream.time_base)

        def _decode_from(target_idx: int) -> Any:
            target_pts = start_time + int(target_idx * ticks_per_frame)
            container.seek(max(0, target_pts), stream=stream, backward=True)
            last_frame = None
            for frame in container.decode(stream):
                last_frame = frame
                if frame.pts is not None and round((frame.pts - start_time) / ticks_per_frame) >= index:
                    break
            return last_frame

        frame = _decode_from(index)
        if frame is None and index > 0:
            # Seek landed past the last decodable keyframe; back off to recover the final frame.
            frame = _decode_from(max(0, index - 30))
        if frame is None:
            raise RuntimeError(f"Failed to decode frame {index} from {path}")
        return frame.to_ndarray(format="rgb24")

    def get_frame_pair(self, path: Path, prev_index: int, curr_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode (prev_index, curr_index) with a SINGLE keyframe seek when prev_index <= curr_index."""
        prev_index = max(0, int(prev_index))
        curr_index = max(0, int(curr_index))
        if prev_index >= curr_index:
            img = self.get_frame(path, curr_index)
            return img, img
        if path not in self._open:
            import av

            container = av.open(str(path))
            container.streams.video[0].codec_context.thread_count = 1
            self._open[path] = container
            if len(self._open) > self._max:
                self._open.popitem(last=False)[1].close()
        self._open.move_to_end(path)
        container = self._open[path]
        stream = container.streams.video[0]
        start_time = int(stream.start_time or 0)
        ticks_per_frame = 1.0 / float(stream.average_rate * stream.time_base)

        def _decode_pair(seek_idx: int) -> tuple[Any, Any]:
            target_pts = start_time + int(seek_idx * ticks_per_frame)
            container.seek(max(0, target_pts), stream=stream, backward=True)
            prev_f = None
            curr_f = None
            last_f = None
            for frame in container.decode(stream):
                last_f = frame
                if frame.pts is None:
                    continue
                f_idx = round((frame.pts - start_time) / ticks_per_frame)
                if prev_f is None and f_idx >= prev_index:
                    prev_f = frame
                if f_idx >= curr_index:
                    curr_f = frame
                    break
            if prev_f is None:
                prev_f = last_f
            if curr_f is None:
                curr_f = last_f
            return prev_f, curr_f

        prev_f, curr_f = _decode_pair(prev_index)
        if prev_f is None and prev_index > 0:
            prev_f, curr_f = _decode_pair(max(0, prev_index - 30))
        if prev_f is None or curr_f is None:
            raise RuntimeError(f"Failed to decode frames ({prev_index}, {curr_index}) from {path}")
        prev_rgb = prev_f.to_ndarray(format="rgb24")
        curr_rgb = prev_rgb if curr_f is prev_f else curr_f.to_ndarray(format="rgb24")
        return prev_rgb, curr_rgb


class SweepBenchDataset(Dataset):
    """Returns FAR training samples from SWEEP-Bench LeRobot roots.

    Supports both:
    - Legacy FAR (`dual_view=False`): `images`, `actions`, `valid`, `task_id` (+ optional 9-D `state`).
    - KineFlow-FAR (`dual_view=True`): `views` `(V,3,224,224)`, `actions` (optionally delta-joints for 0..6),
      `valid`, `task_id`, `prompt_tokens`, 8-D `state`, and optional 1-D `belt_speed`.
    """

    def __init__(
        self,
        data_roots: Sequence[str | Path],
        horizon: int = 16,
        *,
        norm_mode: str = "meanstd",
        norm_stats: dict[str, Any] | None = None,
        state_norm_stats: dict[str, Any] | None = None,
        task_registry: dict[str, int] | None = None,
        max_episodes: int | None = None,
        use_state: bool = False,
        dual_view: bool = False,
        raw_views: bool = False,
        image_size: int = 224,
        history_frames: int = 1,
        history_stride: int = 4,
        history_drop_prob: float = 0.0,
        delta_joints: bool = False,
        separate_speed: bool = False,
        include_prompt_tokens: bool = False,
        prompt_vocab_size: int = PROMPT_VOCAB_SIZE,
        max_prompt_tokens: int = MAX_PROMPT_TOKENS,
        speed_conditioned: bool = True,
        load_speed_target: bool = False,
    ) -> None:
        self.horizon = int(horizon)
        self.dual_view = bool(dual_view)
        self.raw_views = bool(raw_views)
        self.image_size = int(image_size)
        self.history_frames = int(history_frames)
        self.history_stride = int(history_stride)
        self.history_drop_prob = float(history_drop_prob)
        self.delta_joints = bool(delta_joints)
        self.separate_speed = bool(separate_speed)
        self.include_prompt_tokens = bool(include_prompt_tokens)
        self.speed_conditioned = bool(speed_conditioned)
        self.load_speed_target = bool(load_speed_target or speed_conditioned)
        if self.delta_joints and not use_state:
            raise ValueError("delta_joints=True requires use_state=True.")
        if self.history_frames not in (1, 2):
            raise ValueError("history_frames must be 1 or 2.")

        raw_rows = scan_sweep_roots(data_roots, max_episodes=max_episodes)
        if task_registry is not None:
            self.task_registry = dict(task_registry)
            unknown = sorted({str(r["task_prompt"]) for r in raw_rows if str(r["task_prompt"]) not in self.task_registry})
            if unknown:
                raise ValueError(f"Dataset contains prompts missing from provided task_registry (first 3: {unknown[:3]})")
        else:
            self.task_registry = build_task_registry(raw_rows)
        self.episodes = [
            EpisodeRecord(
                parquet_path=r["parquet_path"],
                episode_index=r["episode_index"],
                length=r["length"],
                task_prompt=r["task_prompt"],
                task_id=self.task_registry[r["task_prompt"]],
                format_version=r["format_version"],
                row_offset=r.get("row_offset", 0),
                fps=r.get("fps", 20),
                ext_video_path=r.get("ext_video_path"),
                ext_from_frame=r.get("ext_from_frame", 0),
                wrist_video_path=r.get("wrist_video_path"),
                wrist_from_frame=r.get("wrist_from_frame", 0),
            )
            for r in raw_rows
        ]
        self.ends = np.cumsum([ep.length for ep in self.episodes])
        self._episode_speeds: np.ndarray | None = None

        need_state = bool(use_state)
        need_speed = bool(use_state and (self.load_speed_target or not self.separate_speed))
        computed_action, computed_state, ep_speeds = self._scan_episode_stats(
            need_action=(norm_stats is None),
            need_state=(need_state and state_norm_stats is None),
            need_speed=need_speed,
        )
        self._episode_speeds = ep_speeds
        if norm_stats is None:
            norm_stats = computed_action
        self.normalizer = SweepNormalizer(norm_stats, mode=norm_mode)
        if need_state:
            self.state_normalizer = SweepNormalizer(state_norm_stats or computed_state, mode="meanstd")
        else:
            self.state_normalizer = None
        self.action_dim = self.normalizer.action_dim

        self._prompt_tokens_by_id: dict[int, torch.Tensor] = {}
        if self.include_prompt_tokens:
            for prompt, tid in self.task_registry.items():
                self._prompt_tokens_by_id[tid] = torch.tensor(
                    tokenize_prompt(prompt, vocab_size=prompt_vocab_size, max_tokens=max_prompt_tokens),
                    dtype=torch.long,
                )

        self._pq_cache: OrderedDict[Path, dict[str, Any]] = OrderedDict()
        self._videos = _VideoReader()

    def _scan_episode_stats(
        self,
        *,
        need_action: bool,
        need_state: bool,
        need_speed: bool,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, np.ndarray | None]:
        """Single-pass parquet scan sliced strictly to `self.episodes` for action/delta, state, and speed."""
        import pyarrow.parquet as pq

        cols: list[str] = []
        if need_action:
            cols.append("action")
        if need_state or (need_action and self.delta_joints):
            cols.append(STATE_COL)
        if need_speed:
            cols.append(SPEED_COL)
        if not cols:
            return None, None, None

        by_file: dict[Path, list[tuple[int, EpisodeRecord]]] = {}
        for idx, ep in enumerate(self.episodes):
            by_file.setdefault(ep.parquet_path, []).append((idx, ep))

        action_chunks: list[np.ndarray] = []
        state_chunks: list[np.ndarray] = []
        ep_speeds = np.zeros(len(self.episodes), dtype=np.float32) if need_speed else None
        speed_warned = False
        # Representative offsets across the horizon for exact delta-joint statistics without memory blowup.
        offsets = sorted({0, self.horizon // 4, self.horizon // 2, (3 * self.horizon) // 4, self.horizon - 1})

        for pq_path, ep_list in by_file.items():
            table = pq.read_table(pq_path, columns=cols)
            raw_act = _arrow_column_to_f32(table.column("action")) if "action" in cols else None
            raw_st = _arrow_column_to_f32(table.column(STATE_COL)) if STATE_COL in cols else None
            raw_spd = _arrow_column_to_f32(table.column(SPEED_COL)) if SPEED_COL in cols else None
            if raw_spd is not None:
                if raw_spd.ndim == 2 and raw_spd.shape[1] != 1:
                    raise ValueError(f"Expected 1-D {SPEED_COL}, got shape {raw_spd.shape} in {pq_path}")
                raw_spd = raw_spd.reshape(-1)
                if not speed_warned and len(raw_spd) > 0:
                    s_min, s_max = float(raw_spd.min()), float(raw_spd.max())
                    if s_min < -3.0 or s_max > 3.0:
                        logging.warning(
                            "%s values [%.3f, %.3f] are outside expected encoded range [-2, 2] in %s",
                            SPEED_COL, s_min, s_max, pq_path,
                        )
                        speed_warned = True

            for ep_idx, ep in ep_list:
                sl = slice(ep.row_offset, ep.row_offset + ep.length)
                if need_state and raw_st is not None:
                    state_chunks.append(raw_st[sl])
                if ep_speeds is not None and raw_spd is not None:
                    ep_speeds[ep_idx] = float(np.mean(raw_spd[sl]))
                if need_action and raw_act is not None:
                    act_ep = raw_act[sl]
                    if self.delta_joints:
                        assert raw_st is not None
                        st_ep = raw_st[sl]
                        length = len(act_ep)
                        idx_base = np.arange(length)
                        for off in offsets:
                            target = act_ep[np.minimum(idx_base + off, length - 1)].copy()
                            target[:, :7] -= st_ep[:, :7]
                            action_chunks.append(target)
                    else:
                        action_chunks.append(act_ep)

        act_stats = compute_norm_stats(np.concatenate(action_chunks, axis=0)) if need_action else None
        st_stats = compute_norm_stats(np.concatenate(state_chunks, axis=0)) if need_state else None
        return act_stats, st_stats, ep_speeds

    def speed_balance_weights(self, power: float = 0.0) -> torch.Tensor:
        """Per-frame sampling weights that equalize total frame mass across speed buckets.

        Default `power=0.0` balances speeds cleanly without double-penalizing long episodes (e.g. 0.10 m/s).
        """
        lengths = np.array([ep.length for ep in self.episodes], dtype=np.float64)
        ep_weights = np.power(np.maximum(lengths, 1.0), -power) if power != 0.0 else np.ones_like(lengths)
        if self._episode_speeds is not None and len(self._episode_speeds) == len(self.episodes):
            # Bin encoded speeds into 0.25-wide buckets and equalize total frame mass across speed buckets.
            buckets = np.round(self._episode_speeds * 4.0).astype(np.int64)
            uniq, inv = np.unique(buckets, return_inverse=True)
            if len(uniq) > 1:
                bucket_mass = np.bincount(inv, weights=lengths * ep_weights)
                ep_weights = ep_weights / np.maximum(bucket_mass[inv], 1e-6)
        frame_weights = np.repeat(ep_weights, lengths.astype(np.int64))
        frame_weights = frame_weights / frame_weights.mean()
        return torch.from_numpy(frame_weights.astype(np.float64))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pq_cache"] = OrderedDict()
        state["_videos"] = _VideoReader()
        return state

    def __len__(self) -> int:
        return int(self.ends[-1])

    def _read_parquet(self, ep: EpisodeRecord) -> dict[str, Any]:
        if ep.parquet_path not in self._pq_cache:
            import pyarrow.parquet as pq

            numeric = ["action"]
            if self.state_normalizer is not None:
                numeric.append(STATE_COL)
                if self.load_speed_target or not self.separate_speed:
                    numeric.append(SPEED_COL)
            cols = list(numeric)
            if ep.format_version != "v3.0":
                cols.extend([EXTERIOR_COL, WRIST_COL])
            table = pq.read_table(ep.parquet_path, columns=cols)
            self._pq_cache[ep.parquet_path] = {
                **{col: _arrow_column_to_f32(table.column(col)) for col in numeric},
                EXTERIOR_COL: table.column(EXTERIOR_COL).to_pylist() if ep.format_version != "v3.0" else None,
                WRIST_COL: table.column(WRIST_COL).to_pylist() if ep.format_version != "v3.0" else None,
            }
            if len(self._pq_cache) > 8:
                self._pq_cache.popitem(last=False)
        self._pq_cache.move_to_end(ep.parquet_path)
        return self._pq_cache[ep.parquet_path]

    def _load_ext(self, ep: EpisodeRecord, pq_data: dict[str, Any], local: int) -> np.ndarray:
        if ep.format_version == "v3.0":
            return self._videos.get_frame(ep.ext_video_path, ep.ext_from_frame + local)
        ext_raw = pq_data[EXTERIOR_COL][ep.row_offset + local]
        return _decode_rgb_bytes(ext_raw["bytes"] if isinstance(ext_raw, dict) else ext_raw)

    def _load_rgb(self, ep: EpisodeRecord, pq_data: dict[str, Any], local: int) -> tuple[np.ndarray, np.ndarray]:
        if ep.format_version == "v3.0":
            ext = self._videos.get_frame(ep.ext_video_path, ep.ext_from_frame + local)
            wrist = self._videos.get_frame(ep.wrist_video_path, ep.wrist_from_frame + local)
            return ext, wrist
        row = ep.row_offset + local
        ext_raw = pq_data[EXTERIOR_COL][row]
        wrist_raw = pq_data[WRIST_COL][row]
        ext = _decode_rgb_bytes(ext_raw["bytes"] if isinstance(ext_raw, dict) else ext_raw)
        wrist = _decode_rgb_bytes(wrist_raw["bytes"] if isinstance(wrist_raw, dict) else wrist_raw)
        return ext, wrist

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ep_idx = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[ep_idx]
        local = int(index - (self.ends[ep_idx - 1] if ep_idx else 0))
        pq_data = self._read_parquet(ep)

        want_prev = self.dual_view and self.history_frames >= 2
        prev_local = max(0, local - self.history_stride) if want_prev else local
        drop_prev = want_prev and (
            prev_local == local or (self.history_drop_prob > 0.0 and np.random.random() < self.history_drop_prob)
        )
        if want_prev and not drop_prev and ep.format_version == "v3.0":
            prev_ext, ext = self._videos.get_frame_pair(
                ep.ext_video_path, ep.ext_from_frame + prev_local, ep.ext_from_frame + local
            )
            wrist = self._videos.get_frame(ep.wrist_video_path, ep.wrist_from_frame + local)
        else:
            ext, wrist = self._load_rgb(ep, pq_data, local)
            prev_ext = ext if (not want_prev or drop_prev) else self._load_ext(ep, pq_data, prev_local)

        ext_t = torch.from_numpy(np.array(ext, dtype=np.uint8, copy=True)).permute(2, 0, 1)
        wrist_t = torch.from_numpy(np.array(wrist, dtype=np.uint8, copy=True)).permute(2, 0, 1)

        actions = pq_data["action"][ep.row_offset : ep.row_offset + ep.length]
        positions = local + np.arange(self.horizon)
        valid = torch.from_numpy((positions < len(actions))[:, None])
        target_np = np.array(actions[positions.clip(max=len(actions) - 1)], dtype=np.float32)

        row = ep.row_offset + local
        if self.delta_joints:
            curr_joints = pq_data[STATE_COL][row]
            target_np[:, :7] = target_np[:, :7] - curr_joints[:7]
        target = torch.from_numpy(target_np)

        sample: dict[str, torch.Tensor] = {
            "actions": self.normalizer.normalize(target),
            "valid": valid,
            "task_id": torch.tensor(ep.task_id, dtype=torch.long),
        }
        if self.dual_view:
            sample["has_prev"] = torch.tensor(bool(want_prev and not drop_prev), dtype=torch.bool)
            if want_prev:
                prev_ext_t = ext_t if drop_prev else torch.from_numpy(np.array(prev_ext, dtype=np.uint8, copy=True)).permute(2, 0, 1)
                cam_list = [ext_t, wrist_t, prev_ext_t]
            else:
                cam_list = [ext_t, wrist_t]
            if self.raw_views:
                # Ship compact uint8 views over PCIe and run fused bilinear + normalize on GPU.
                sample["views_u8"] = torch.stack(cam_list, dim=0)
            else:
                sample["views"] = preprocess_views(
                    [c.unsqueeze(0) for c in cam_list], size=(self.image_size, self.image_size)
                )[0]
        else:
            sample["images"] = preprocess((ext_t.unsqueeze(0), wrist_t.unsqueeze(0)), "SWEEP-Bench")[0]

        if self.include_prompt_tokens:
            sample["prompt_tokens"] = self._prompt_tokens_by_id[ep.task_id]

        if self.state_normalizer is not None:
            joints = self.state_normalizer.normalize(torch.from_numpy(pq_data[STATE_COL][row].copy()))
            if self.separate_speed:
                sample["state"] = joints
                if self.load_speed_target:
                    sample["belt_speed"] = torch.from_numpy(pq_data[SPEED_COL][row].reshape(1).copy())
            else:
                sample["state"] = torch.cat((joints, torch.from_numpy(pq_data[SPEED_COL][row].reshape(1).copy())))
        return sample
