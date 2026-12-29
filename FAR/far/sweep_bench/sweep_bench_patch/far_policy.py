"""SWEEP-Bench client adapter for FAR (`python -m far.sweep_bench.serve`)."""

from __future__ import annotations

import os

from sweep_bench.policies.ee_dom import validate_declared_camera_vintage
from sweep_bench.policies.openpi import OpenPiDroidPolicy


class FARPolicy(OpenPiDroidPolicy):
    """Adapter for FAR checkpoints served via `python -m far.sweep_bench.serve`."""

    MODEL = "far"

    def __init__(self, host: str, port: int, prompt: str = "", replan_every: int = 8) -> None:
        super().__init__(host=host, port=port, prompt=prompt, replan_every=replan_every)
        metadata = self._client.get_server_metadata()
        if metadata.get("model") != self.MODEL:
            raise ValueError(
                f"server at {host}:{port} declares model {metadata.get('model')!r}, expected {self.MODEL!r}"
            )
        validate_declared_camera_vintage(metadata.get("bench_schema"), expected=self._SCHEMA.name)
        horizon = int(metadata.get("action_horizon", replan_every))
        server_replan = int(metadata.get("replan_every", replan_every))
        env_replan = os.environ.get("FAR_REPLAN_EVERY")
        if env_replan is not None and env_replan.strip():
            server_replan = max(1, int(env_replan))
        self.replan_every = min(server_replan, horizon)
