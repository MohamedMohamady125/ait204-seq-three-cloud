"""The request-validation layer must enforce input length and dtype
before any model code runs."""

from tests.conftest import make_window


def test_correct_length_accepted(api_client):
    resp = api_client.post("/predict", json={"window": make_window(72)})
    assert resp.status_code == 200


def test_too_short_rejected(api_client):
    resp = api_client.post("/predict", json={"window": make_window(71)})
    assert resp.status_code == 422


def test_too_long_rejected(api_client):
    resp = api_client.post("/predict", json={"window": make_window(73)})
    assert resp.status_code == 422


def test_non_numeric_rejected(api_client):
    window = make_window(72)
    body = {"window": window[:-1] + ["warm"]}
    assert api_client.post("/predict", json=body).status_code == 422


def test_non_finite_rejected(api_client):
    window = make_window(72)
    raw = '{"window": [' + ",".join(str(v) for v in window[:-1]) + ',NaN]}'
    resp = api_client.post("/predict", content=raw,
                           headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


def test_implausible_temperature_rejected(api_client):
    window = make_window(72)
    body = {"window": window[:-1] + [999.0]}
    assert api_client.post("/predict", json=body).status_code == 422


def test_batch_size_capped(api_client):
    one = {"window": make_window(72)}
    resp = api_client.post("/predict_batch", json={"windows": [one] * 33})
    assert resp.status_code == 422
    resp = api_client.post("/predict_batch", json={"windows": [one] * 2})
    assert resp.status_code == 200
    assert len(resp.json()) == 2
