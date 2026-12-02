"""Model serving: the attention forecaster plus the scaler, loaded
once. Returns the forecast and the full attention matrix."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from shared.model import AttentionForecaster, build_model
from shared.windows import INPUT_HOURS, Scaler, window_hash

ROOT = Path(__file__).resolve().parents[1]
SERVING_MODEL = "attention"


@dataclass
class Forecast:
    input_hash: str
    forecast: list[float]            # next 24 hourly temperatures (degC)
    attention: list[list[float]]     # 72 x 72 matrix
    attention_mean: list[float]      # mean over queries, length 72


@lru_cache(maxsize=None)
def get_scaler() -> Scaler:
    return Scaler.from_json((ROOT / "models" / "scaler.json").read_text())


@lru_cache(maxsize=None)
def get_model(model_type: str) -> torch.nn.Module:
    model = build_model(model_type)
    state = torch.load(ROOT / "models" / f"{model_type}.pt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(window: list[float]) -> Forecast:
    if len(window) != INPUT_HOURS:
        raise ValueError(f"window must have {INPUT_HOURS} values")
    scaler = get_scaler()
    model: AttentionForecaster = get_model(SERVING_MODEL)
    x = torch.tensor([scaler.transform(window)], dtype=torch.float32)
    out = model(x)[0]
    attn = model.attention.last_attention[0]      # 72 x 72

    return Forecast(
        input_hash=window_hash(window),
        forecast=[round(v, 3) for v in scaler.inverse(out.tolist())],
        attention=[[round(float(v), 6) for v in row] for row in attn],
        attention_mean=[round(float(v), 6) for v in attn.mean(dim=0)],
    )
