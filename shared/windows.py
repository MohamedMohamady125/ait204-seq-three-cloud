"""Windowing, scaling, and hashing shared by training and serving.

The forecasting task: given INPUT_HOURS consecutive hourly temperatures,
predict the next OUTPUT_HOURS hourly temperatures.
"""

from __future__ import annotations

import hashlib
import json

INPUT_HOURS = 72
OUTPUT_HOURS = 24


class Scaler:
    """Standardize with train-split statistics; identical at train and
    serve time (persisted to models/scaler.json)."""

    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std

    def transform(self, values):
        return [(v - self.mean) / self.std for v in values]

    def inverse(self, values):
        return [v * self.std + self.mean for v in values]

    def to_json(self) -> str:
        return json.dumps({"mean": self.mean, "std": self.std})

    @classmethod
    def from_json(cls, text: str) -> "Scaler":
        d = json.loads(text)
        return cls(d["mean"], d["std"])


def window_hash(values: list[float]) -> str:
    """Stable SHA-256 of an input window (rounded to kill float noise)."""
    canon = ",".join(f"{v:.4f}" for v in values)
    return hashlib.sha256(canon.encode()).hexdigest()


def build_windows(values: list[float]):
    """Slide over a contiguous series: yields (input 72, target 24)."""
    total = INPUT_HOURS + OUTPUT_HOURS
    for i in range(len(values) - total + 1):
        yield values[i:i + INPUT_HOURS], values[i + INPUT_HOURS:i + total]
