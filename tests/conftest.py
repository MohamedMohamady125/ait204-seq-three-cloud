from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAKE_RUN_ID = "00000000-0000-0000-0000-000000000000"


def make_window(hours: int = 72) -> list[float]:
    """A deterministic plausible temperature window: daily sinusoid."""
    return [round(10.0 + 8.0 * math.sin(2 * math.pi * h / 24), 2)
            for h in range(hours)]


@pytest.fixture
def api_client(monkeypatch):
    """TestClient with Supabase stubbed out: exercises validation,
    inference, and the attention path without any network."""
    from api import db

    monkeypatch.setattr(db, "serving_run_id", lambda name: FAKE_RUN_ID)
    monkeypatch.setattr(db, "insert_prediction", lambda *a, **k: {"id": "t"})
    monkeypatch.setattr(db, "ping", lambda: True)

    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)
