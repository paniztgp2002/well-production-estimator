import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from production_estimator.api import app
from production_estimator.data import add_well_test_features, clean

client = TestClient(app)

DAY = {
    "well": "15/9-F-12",
    "on_stream_hours": 24,
    "choke_opening_pct": 60.0,
    "wellhead_pressure": 30.0,
    "wellhead_temperature": 80.0,
    "tubing_pressure_drop": 190.0,
    "choke_pressure_drop": 5.0,
    "downhole_pressure": None,
    "downhole_temperature": None,
    "annulus_pressure": 20.0,
    "last_test": {"oil_rate_per_hour": 20.0, "days_ago": 3, "choke_opening_pct": 60.0, "wellhead_pressure": 31.0, "tubing_pressure_drop": 188.0},
}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_estimate_stays_close_to_recent_test_when_sensors_barely_moved():
    response = client.post("/estimate", json=DAY)
    assert response.status_code == 200
    body = response.json()
    assert body["last_test_only_estimate"] == 480.0
    assert 0.5 < body["correction_factor"] < 1.5
    assert body["known_well"] is True


def test_unknown_well_is_flagged_not_rejected():
    body = client.post("/estimate", json={**DAY, "well": "NEW-WELL"}).json()
    assert body["known_well"] is False


def test_rejects_more_than_24_hours():
    assert client.post("/estimate", json={**DAY, "on_stream_hours": 30}).status_code == 422


def test_examples_have_measured_answer():
    rows = client.get("/examples").json()
    assert rows and all("oil_volume" in r for r in rows)


def _raw(rows):
    base = {
        "WELL_TYPE": "OP", "FLOW_KIND": "production", "NPD_WELL_BORE_NAME": "W1", "AVG_DOWNHOLE_PRESSURE": 250.0,
        "AVG_DOWNHOLE_TEMPERATURE": 100.0, "AVG_DP_TUBING": 150.0, "AVG_ANNULUS_PRESS": 10.0, "AVG_CHOKE_SIZE_P": 50.0,
        "AVG_WHP_P": 30.0, "AVG_WHT_P": 70.0, "DP_CHOKE_SIZE": 5.0, "ON_STREAM_HRS": 24.0, "BORE_OIL_VOL": 480.0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_clean_treats_zero_gauge_as_missing_and_drops_bad_rows():
    raw = _raw([
        {"DATEPRD": "2014-01-01", "AVG_DOWNHOLE_PRESSURE": 0.0},
        {"DATEPRD": "2014-01-02", "ON_STREAM_HRS": 0.0},              # shut in
        {"DATEPRD": "2014-01-03", "WELL_TYPE": "WI"},                 # injector
        {"DATEPRD": "2014-01-04", "BORE_OIL_VOL": "1300.07+U2:X135"}, # spreadsheet junk
    ])
    df, report = clean(raw)
    assert len(df) == 1
    assert np.isnan(df.loc[0, "downhole_pressure"])
    assert report["zero_readings_set_to_missing"]["downhole_pressure"] == 1


def test_well_test_features_never_use_the_same_day():
    days = pd.date_range("2014-01-01", periods=15, freq="D")
    raw = _raw([{"DATEPRD": d, "BORE_OIL_VOL": 24.0 * (i + 1)} for i, d in enumerate(days)])
    df, _ = clean(raw)
    out = add_well_test_features(df, test_every_days=7)
    test_day = out[out["date"] == pd.Timestamp("2014-01-08")].iloc[0]
    # Day 8 is itself a test day; it must use the previous test (day 1, rate 1 per hour), not its own value.
    assert test_day["last_test_rate"] == pytest.approx(1.0)
    assert test_day["days_since_test"] == 7
