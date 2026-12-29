#!/usr/bin/env python3
"""Summarize completed 80-task SWEEP-Bench evaluation logs into summary.json and summary.md."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import re
import sys


def load_taxonomy(sweep_bench_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Return ordered list of short task names and short_name -> taxonomy group without importing sapien."""
    naming_py = sweep_bench_dir / "sweep_bench" / "tasks" / "naming.py"
    tasks: list[str] = []
    groups: dict[str, str] = {}
    if naming_py.is_file():
        spec = importlib.util.spec_from_file_location("_sweep_naming_standalone", naming_py)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.modules.pop(spec.name, None)
            for full_name, meta in mod.TASK_NAMING.items():
                short = full_name.removeprefix("Conveyor").removesuffix("-v0")
                tasks.append(short)
                groups[short] = str(meta.group)
    return tasks, groups


def parse_log(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    if "exec=" not in text:
        return None
    succ = len(re.findall(r'"success":\s*true', text))
    fail = len(re.findall(r'"success":\s*false', text))
    total = succ + fail
    if total == 0:
        m = re.search(r"success_rate:\s*([0-9.]+)\s*\((\d+)\s*eps", text)
        if m:
            total = int(m.group(2))
            succ = int(round(float(m.group(1)) * total))
    return (succ, total) if total > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize 80-task SWEEP-Bench evaluation logs.")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--sweep-bench-dir", type=Path, default=Path.home() / "code" / "SWEEP-Bench")
    parser.add_argument(
        "--speeds",
        nargs="+",
        default=["0.10", "0.125", "0.15", "0.175", "0.20", "0.225", "0.25", "0.275", "0.30", "0.325", "0.35", "0.375", "0.40"],
    )
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    ordered_tasks, group_map = load_taxonomy(args.sweep_bench_dir.resolve())
    if not ordered_tasks:
        discovered = sorted({p.stem.rsplit("_", 1)[0] for p in eval_dir.glob("*_*.log") if not p.name.startswith("server_")})
        ordered_tasks = discovered

    per_speed: dict[str, list[int]] = {s: [0, 0] for s in args.speeds}
    per_group: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_task: dict[str, dict[str, dict[str, float | int] | None]] = {}
    missing: list[str] = []

    for task in ordered_tasks:
        per_task[task] = {}
        grp = group_map.get(task, "Unknown")
        for speed in args.speeds:
            res = parse_log(eval_dir / f"{task}_{speed}.log")
            if res is None:
                per_task[task][speed] = None
                missing.append(f"{task}_{speed}")
                continue
            succ, total = res
            per_task[task][speed] = {"successes": succ, "episodes": total, "rate": round(succ / total, 4)}
            per_speed[speed][0] += succ
            per_speed[speed][1] += total
            per_group[grp][0] += succ
            per_group[grp][1] += total

    total_succ = sum(v[0] for v in per_speed.values())
    total_eps = sum(v[1] for v in per_speed.values())
    overall_rate = (total_succ / total_eps) if total_eps else 0.0

    summary = {
        "eval_dir": str(eval_dir),
        "tasks_expected": len(ordered_tasks),
        "cells_completed": len(ordered_tasks) * len(args.speeds) - len(missing),
        "cells_expected": len(ordered_tasks) * len(args.speeds),
        "missing_cells": missing,
        "overall": {"successes": total_succ, "episodes": total_eps, "rate": round(overall_rate, 4)},
        "by_speed": {
            s: {"successes": v[0], "episodes": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0}
            for s, v in per_speed.items()
        },
        "by_group": {
            g: {"successes": v[0], "episodes": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0}
            for g, v in per_group.items()
        },
        "by_task": per_task,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# SWEEP-Bench 80-Task Summary (`{eval_dir.name}`)",
        "",
        f"- **Cells completed:** {summary['cells_completed']} / {summary['cells_expected']}",
        f"- **Overall:** **{overall_rate * 100:.2f}%** ({total_succ} / {total_eps})",
        "",
        "## By Belt Speed",
        "| Speed (m/s) | Successes | Episodes | Success Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for s in args.speeds:
        v = summary["by_speed"][s]
        lines.append(f"| {s} | {v['successes']} | {v['episodes']} | **{v['rate'] * 100:.2f}%** |")

    lines.extend([
        "",
        "## By Taxonomy Group",
        "| Group | Successes | Episodes | Success Rate |",
        "| --- | ---: | ---: | ---: |",
    ])
    for g, v in summary["by_group"].items():
        lines.append(f"| {g} | {v['successes']} | {v['episodes']} | {v['rate'] * 100:.2f}% |")

    lines.extend([
        "",
        "## Per-Task Breakdown",
        "| Task | Group | " + " | ".join(args.speeds) + " | Mean |",
        "| --- | --- | " + " | ".join(["---:"] * (len(args.speeds) + 1)) + " |",
    ])
    for task in ordered_tasks:
        grp = group_map.get(task, "Unknown")
        cols = []
        t_s = t_e = 0
        for s in args.speeds:
            cell = per_task[task][s]
            if cell is None:
                cols.append("—")
            else:
                cols.append(f"{cell['rate'] * 100:.0f}% ({cell['successes']}/{cell['episodes']})")
                t_s += int(cell["successes"])
                t_e += int(cell["episodes"])
        mean_str = f"{(t_s / t_e) * 100:.1f}%" if t_e else "—"
        lines.append(f"| {task} | {grp} | " + " | ".join(cols) + f" | {mean_str} |")

    if missing:
        lines.extend(["", f"## Missing Cells ({len(missing)})", ", ".join(missing)])

    md = "\n".join(lines) + "\n"
    (eval_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
