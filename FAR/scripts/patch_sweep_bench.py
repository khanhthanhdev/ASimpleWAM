"""Idempotently register the `far` policy adapter inside a SWEEP-Bench checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PATCH_POLICY_SRC = (
    Path(__file__).resolve().parent.parent
    / "far"
    / "sweep_bench"
    / "sweep_bench_patch"
    / "far_policy.py"
)


def _insert_after(text: str, anchor: str, insertion: str, *, guard: str, label: str) -> str:
    if guard in text:
        return text
    if anchor not in text:
        raise RuntimeError(f"Could not find anchor in {label}:\n{anchor}")
    return text.replace(anchor, anchor + insertion, 1)


def patch_sweep_bench(sweep_bench_dir: Path) -> None:
    root = sweep_bench_dir.resolve()
    policies_dir = root / "sweep_bench" / "policies"
    eval_mod = root / "sweep_bench" / "evaluation.py"
    eval_cli = root / "scripts" / "eval.py"

    for required in (policies_dir, eval_mod, eval_cli):
        if not required.exists():
            raise FileNotFoundError(f"Expected SWEEP-Bench path not found: {required}")

    dest_policy = policies_dir / "far.py"
    shutil.copy2(PATCH_POLICY_SRC, dest_policy)
    print(f"[patch] Installed {dest_policy}")

    eval_text = eval_mod.read_text(encoding="utf-8")
    eval_text = _insert_after(
        eval_text,
        '    "cosmospolicy",\n',
        '    "far",\n',
        guard='"far",',
        label=str(eval_mod),
    )
    eval_text = _insert_after(
        eval_text,
        '    if name == "cosmospolicy":\n'
        '        from sweep_bench.policies.cosmospolicy import CosmosPolicyDroidPolicy\n'
        '\n'
        '        return CosmosPolicyDroidPolicy(host=host, port=port, prompt=prompt)\n',
        '    if name == "far":\n'
        '        from sweep_bench.policies.far import FARPolicy\n'
        '\n'
        '        return FARPolicy(host=host, port=port, prompt=prompt)\n',
        guard='if name == "far":',
        label=str(eval_mod),
    )
    eval_mod.write_text(eval_text, encoding="utf-8")
    print(f"[patch] Registered 'far' in {eval_mod}")

    cli_text = eval_cli.read_text(encoding="utf-8")
    cli_text = _insert_after(
        cli_text,
        '    "cosmospolicy",\n',
        '    "far",\n',
        guard='"far",',
        label=str(eval_cli),
    )
    cli_text = _insert_after(
        cli_text,
        '_SPEED_TOKEN_POLICIES = (',
        '"far", ',
        guard='_SPEED_TOKEN_POLICIES = ("far", ',
        label=str(eval_cli),
    )
    eval_cli.write_text(cli_text, encoding="utf-8")
    print(f"[patch] Registered 'far' in {eval_cli}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register the FAR policy client inside SWEEP-Bench.")
    parser.add_argument("--sweep-bench-dir", type=Path, required=True, help="Path to cloned SWEEP-Bench repo.")
    args = parser.parse_args()
    patch_sweep_bench(args.sweep_bench_dir)


if __name__ == "__main__":
    main()
