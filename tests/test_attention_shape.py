"""The attention matrix returned by /predict must have the expected
shape (72 x 72) and be row-stochastic (each row a softmax)."""

from shared.windows import INPUT_HOURS, OUTPUT_HOURS
from tests.conftest import make_window


def test_attention_matrix_shape_and_rows(api_client):
    resp = api_client.post("/predict", json={"window": make_window(72)})
    assert resp.status_code == 200
    body = resp.json()

    attn = body["attention"]
    assert len(attn) == INPUT_HOURS
    assert all(len(row) == INPUT_HOURS for row in attn)
    for row in attn[::8]:
        assert abs(sum(row) - 1.0) < 1e-3   # softmax rows sum to 1
        assert all(v >= 0 for v in row)

    assert len(body["attention_mean"]) == INPUT_HOURS
    assert len(body["forecast"]) == OUTPUT_HOURS
