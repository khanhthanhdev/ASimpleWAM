"""SWEEP-Bench integration for FAR (dataset, normalizer, and WebSocket server)."""

from .normalizer import SweepNormalizer, compute_norm_stats

EXPECTED_SCHEMA = "droid_panda_v3"
EXTERIOR_COL = "exterior_image_1_left"
WRIST_COL = "wrist_image_left"
V3_EXTERIOR_KEY = "observation.images.exterior"
V3_WRIST_KEY = "observation.images.wrist"
STATE_COL = "observation.state"
SPEED_COL = "observation.environment_state"


def encode_belt_speed(speed: float) -> float:
    """Belt speed in m/s as the dataset stores it in `SPEED_COL`: 0.10 to 0.40 m/s maps to -1 to 1."""
    return (abs(speed) - 0.25) / 0.15


__all__ = [
    "EXPECTED_SCHEMA",
    "EXTERIOR_COL",
    "SPEED_COL",
    "STATE_COL",
    "V3_EXTERIOR_KEY",
    "V3_WRIST_KEY",
    "SweepNormalizer",
    "compute_norm_stats",
    "encode_belt_speed",
]
