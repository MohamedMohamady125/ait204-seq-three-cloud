"""FastAPI model tier for the three-cloud forecasting product.

Validation layer: every request body is checked for input length
(exactly 72 hourly values) and dtype (finite floats) by Pydantic
before any model code runs.
"""

from __future__ import annotations

import math
import os
import subprocess

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from api import db, inference
from shared.windows import INPUT_HOURS, OUTPUT_HOURS

TAGS = [
    {"name": "inference", "description": "24-hour temperature forecasts "
     "with attention-weight explanations."},
    {"name": "data", "description": "Training runs and the audited "
     "prediction log, read from Supabase."},
    {"name": "ops", "description": "Health and build metadata."},
]

app = FastAPI(
    title="Three-Cloud Temperature Forecast API",
    description="Model tier: LSTM baseline vs. a hand-written "
    "self-attention forecaster on the Jena Climate corpus.",
    version="1.0.0",
    openapi_tags=TAGS,
)


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request,
                             exc: RequestValidationError) -> JSONResponse:
    # Default handler echoes the invalid input back, which breaks on
    # non-finite floats and would leak inputs into error logs. Return
    # only the locations and messages.
    errors = [{"loc": list(e.get("loc", [])), "msg": str(e.get("msg", "")),
               "type": str(e.get("type", ""))} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


class PredictRequest(BaseModel):
    window: list[float] = Field(
        ..., min_length=INPUT_HOURS, max_length=INPUT_HOURS,
        description=f"The last {INPUT_HOURS} hourly temperatures (degC), "
        "oldest first.")

    @field_validator("window")
    @classmethod
    def all_finite_and_plausible(cls, v: list[float]) -> list[float]:
        for x in v:
            if not math.isfinite(x):
                raise ValueError("window contains a non-finite value")
            if not -60.0 <= x <= 60.0:
                raise ValueError(
                    "temperature out of plausible range [-60, 60] degC")
        return v


class BatchRequest(BaseModel):
    windows: list[PredictRequest] = Field(..., min_length=1, max_length=32)


def _git_sha() -> str:
    sha = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return (subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode().strip())
    except Exception:
        return "unknown"


def _serve_one(window: list[float]) -> dict:
    result = inference.predict(window)
    run_id = db.serving_run_id(inference.SERVING_MODEL)
    if run_id is None:
        raise HTTPException(status_code=503,
                            detail="no training run registered in Supabase")
    db.insert_prediction(result.input_hash, result.forecast,
                         result.attention_mean, run_id)
    return {
        "forecast": result.forecast,
        "attention": result.attention,
        "attention_mean": result.attention_mean,
        "input_hash": result.input_hash,
        "served_by_run_id": run_id,
        "model_type": inference.SERVING_MODEL,
        "horizon_hours": OUTPUT_HOURS,
    }


@app.post("/predict", tags=["inference"])
def predict(req: PredictRequest) -> dict:
    return _serve_one(req.window)


@app.post("/predict_batch", tags=["inference"])
def predict_batch(req: BatchRequest) -> list[dict]:
    return [_serve_one(item.window) for item in req.windows]


@app.get("/predictions", tags=["data"])
def predictions(limit: int = 50) -> list[dict]:
    return db.list_predictions(limit=min(limit, 200))


@app.get("/runs", tags=["data"])
def runs(limit: int = 20) -> list[dict]:
    return db.list_runs(limit=min(limit, 100))


@app.get("/healthz", tags=["ops"])
def healthz() -> dict:
    try:
        inference.get_model(inference.SERVING_MODEL)
        model_ok = True
    except Exception:
        model_ok = False
    supabase_ok = db.ping()
    if not (model_ok and supabase_ok):
        raise HTTPException(status_code=503, detail={
            "model_loader": model_ok, "supabase": supabase_ok})
    return {"status": "ok", "model_loader": model_ok,
            "supabase": supabase_ok}


@app.get("/version", tags=["ops"])
def version() -> dict:
    return {
        "git_sha": _git_sha(),
        "pytorch_version": torch.__version__,
        "serving_model": inference.SERVING_MODEL,
        "supabase_project_ref": db.project_ref(),
    }
