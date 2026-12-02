"""Two sequence models for 24-hour temperature forecasting.

LSTMForecaster: the recurrent baseline.
AttentionForecaster: the recurrent cell replaced by one hand-written
scaled dot-product self-attention block (the assignment forbids
torch.nn.MultiheadAttention) with sinusoidal positional encoding.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from shared.windows import INPUT_HOURS, OUTPUT_HOURS


class LSTMForecaster(nn.Module):
    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                            batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, OUTPUT_HOURS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B x 72 -> B x 72 x 1
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1, :])  # last hidden state


def positional_encoding(length: int, dim: int) -> torch.Tensor:
    pos = torch.arange(length).unsqueeze(1).float()
    i = torch.arange(0, dim, 2).float()
    angles = pos / torch.pow(10000.0, i / dim)
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


class SelfAttentionBlock(nn.Module):
    """Hand-written single-head scaled dot-product self-attention.

    A = softmax(Q K^T / sqrt(d)),  out = A V
    The attention matrix of the last forward pass is kept on
    `self.last_attention` so the API can return it.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = math.sqrt(dim)
        self.norm = nn.LayerNorm(dim)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = torch.bmm(q, k.transpose(1, 2)) / self.scale  # B x T x T
        attn = torch.softmax(scores, dim=-1)
        self.last_attention = attn.detach()
        return self.norm(x + torch.bmm(attn, v))  # residual + layernorm


class AttentionForecaster(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.embed = nn.Linear(1, dim)
        self.register_buffer("pe", positional_encoding(INPUT_HOURS, dim))
        self.attention = SelfAttentionBlock(dim)
        self.head = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, OUTPUT_HOURS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x.unsqueeze(-1)) + self.pe  # B x 72 x d
        h = self.attention(h)
        return self.head(h.mean(dim=1))  # mean-pool over time


def build_model(model_type: str) -> nn.Module:
    if model_type == "lstm":
        return LSTMForecaster()
    if model_type == "attention":
        return AttentionForecaster()
    raise ValueError(f"unknown model type: {model_type}")
