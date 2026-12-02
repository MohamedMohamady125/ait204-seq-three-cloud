"""Round-trip against the real Supabase project: /predict must log a
seq.predictions row joined to a seq.runs row. Env-gated; cleans up."""

import os

import pytest

from tests.conftest import make_window

needs_supabase = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL")
         and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set",
)


@needs_supabase
def test_predict_logs_row_joined_to_run():
    from fastapi.testclient import TestClient

    from api import db
    from api.main import app

    client = TestClient(app)
    window = make_window(72)

    resp = client.post("/predict", json={"window": window})
    assert resp.status_code == 200
    body = resp.json()
    input_hash = body["input_hash"]
    run_id = body["served_by_run_id"]

    try:
        rows = (db.seq().table("predictions")
                .select("id, predicted_value_or_label, served_by_run_id, "
                        "runs(id, model_type)")
                .eq("input_hash", input_hash)
                .order("created_at", desc=True).limit(1).execute()).data
        assert rows, "prediction row was not written"
        row = rows[0]
        assert row["served_by_run_id"] == run_id
        assert row["predicted_value_or_label"] == body["forecast"]
        # the join proves the foreign key resolves to a real runs row
        assert row["runs"]["id"] == run_id
        assert row["runs"]["model_type"] == "attention"
    finally:
        db.seq().table("predictions").delete().eq(
            "input_hash", input_hash).execute()
