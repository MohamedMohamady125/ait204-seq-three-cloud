"""Regression test: a frozen reference input must keep producing the
same forecast. Catches silent weight or scaler changes."""

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "reference.json"


@pytest.mark.skipif(not FIXTURE.exists(),
                    reason="reference fixture not generated yet")
def test_reference_forecast_is_stable(api_client):
    ref = json.loads(FIXTURE.read_text())
    resp = api_client.post("/predict", json={"window": ref["window"]})
    assert resp.status_code == 200
    body = resp.json()

    assert body["input_hash"] == ref["input_hash"]
    for got, expected in zip(body["forecast"], ref["forecast"]):
        assert abs(got - expected) < 0.05
