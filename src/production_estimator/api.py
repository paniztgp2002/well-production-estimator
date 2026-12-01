"""FastAPI service: estimate a well's daily oil volume from its sensors and its latest well test."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from production_estimator.models import FEATURES

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "estimator.joblib"))
EXAMPLES_PATH = MODEL_PATH.parent / "demo_examples.json"

@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        get_bundle()  # load the model before the first request
    except RuntimeError:
        pass  # /health reports it
    yield


app = FastAPI(title="Well Production Estimator", version="0.1.0", lifespan=lifespan)


class WellTest(BaseModel):
    oil_rate_per_hour: float = Field(..., ge=0, description="Oil rate measured at the last well test, Sm3 per hour")
    days_ago: int = Field(..., ge=1, le=120)
    choke_opening_pct: float | None = None
    wellhead_pressure: float | None = None
    tubing_pressure_drop: float | None = None
    downhole_pressure: float | None = None


class DayIn(BaseModel):
    well: str = Field(..., examples=["15/9-F-12"])
    on_stream_hours: float = Field(..., gt=0, le=24)
    choke_opening_pct: float | None = None
    wellhead_pressure: float | None = None
    wellhead_temperature: float | None = None
    tubing_pressure_drop: float | None = None
    choke_pressure_drop: float | None = None
    downhole_pressure: float | None = Field(None, description="Leave empty if the gauge has failed")
    downhole_temperature: float | None = None
    annulus_pressure: float | None = None
    last_test: WellTest


class EstimateOut(BaseModel):
    well: str
    estimated_oil_volume: float
    last_test_only_estimate: float
    correction_factor: float
    known_well: bool
    model: str
    latency_ms: float


@lru_cache
def get_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"No model at {MODEL_PATH}. Run `python -m production_estimator.train` first.")
    return joblib.load(MODEL_PATH)


def to_row(day: DayIn) -> pd.DataFrame:
    values = day.model_dump(exclude={"last_test"})
    test = day.last_test
    values["last_test_rate"] = test.oil_rate_per_hour
    values["days_since_test"] = test.days_ago
    for column in ["choke_opening_pct", "wellhead_pressure", "tubing_pressure_drop", "downhole_pressure"]:
        now, then = values.get(column), getattr(test, column)
        values[f"{column}_change"] = None if now is None or then is None else now - then
    row = pd.DataFrame([values])[FEATURES]
    return row.astype({c: float for c in FEATURES if c != "well"})


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/examples")
def examples():
    """Real days from the 2015 to 2016 test period, with the measured oil volume for comparison."""
    if not EXAMPLES_PATH.exists():
        return []
    return json.loads(EXAMPLES_PATH.read_text())


@app.post("/estimate", response_model=EstimateOut)
def estimate(day: DayIn) -> EstimateOut:
    try:
        bundle = get_bundle()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    start = time.perf_counter()
    row = to_row(day)
    estimated = float(bundle["model"].predict(row)[0])
    baseline = day.last_test.oil_rate_per_hour * day.on_stream_hours
    return EstimateOut(
        well=day.well,
        estimated_oil_volume=round(estimated, 1),
        last_test_only_estimate=round(baseline, 1),
        correction_factor=round(estimated / baseline, 3) if baseline > 0 else 1.0,
        known_well=day.well in bundle["wells"],
        model=bundle["name"],
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
