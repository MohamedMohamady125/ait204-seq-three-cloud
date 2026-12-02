"""Supabase persistence for the API tier. All tables live in the
`seq` schema; writes use the service-role key (RLS bypassed), the
Streamlit tier only ever holds the read-only anon key."""

from __future__ import annotations

import os
from functools import lru_cache

from supabase import Client, create_client


@lru_cache(maxsize=1)
def client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


def seq():
    return client().schema("seq")


def project_ref() -> str:
    try:
        host = os.environ["SUPABASE_URL"].split("//", 1)[-1]
        return host.split(".")[0]
    except Exception:
        return "unknown"


def ping() -> bool:
    try:
        seq().table("runs").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def serving_run_id(model_type: str) -> str | None:
    res = (seq().table("runs").select("id")
           .eq("model_type", model_type)
           .order("created_at", desc=True).limit(1).execute())
    return res.data[0]["id"] if res.data else None


def insert_prediction(input_hash: str, forecast: list[float],
                      attention_mean: list[float], run_id: str) -> dict:
    res = seq().table("predictions").insert({
        "input_hash": input_hash,
        "predicted_value_or_label": forecast,
        "attention_vector_json": attention_mean,
        "served_by_run_id": run_id,
    }).execute()
    return res.data[0]


def list_predictions(limit: int = 50) -> list[dict]:
    res = (seq().table("predictions")
           .select("id, input_hash, predicted_value_or_label, "
                   "attention_vector_json, served_by_run_id, created_at, "
                   "runs(model_type)")
           .order("created_at", desc=True).limit(limit).execute())
    return res.data


def list_runs(limit: int = 20) -> list[dict]:
    res = (seq().table("runs")
           .select("id, model_type, hyperparameters, headline_metric, "
                   "metrics, examples, created_at")
           .order("created_at", desc=True).limit(limit).execute())
    return res.data
