"""Download, load and clean daily well production data from the Equinor Volve field.

The raw data is messy in the ways real sensor data usually is: dead downhole gauges report 0 instead of
missing, some cells hold spreadsheet formulas instead of numbers, and producers, injectors and shut-in
days are mixed in one table. Cleaning rules are listed in `clean` and counted in `cleaning_report`.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/ser-arthur/volve-field-data-analysis/main/oilwell_production_data.xlsx"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "volve_production.xlsx"
SHEET = "Daily Production Data"

# Sensors a virtual flow meter can use. Oil, gas and water volumes are measured together at the test
# separator, so gas and water are left out: using them would leak the answer into the inputs.
SENSOR_COLUMNS = {
    "ON_STREAM_HRS": "on_stream_hours",
    "AVG_DOWNHOLE_PRESSURE": "downhole_pressure",
    "AVG_DOWNHOLE_TEMPERATURE": "downhole_temperature",
    "AVG_DP_TUBING": "tubing_pressure_drop",
    "AVG_ANNULUS_PRESS": "annulus_pressure",
    "AVG_CHOKE_SIZE_P": "choke_opening_pct",
    "AVG_WHP_P": "wellhead_pressure",
    "AVG_WHT_P": "wellhead_temperature",
    "DP_CHOKE_SIZE": "choke_pressure_drop",
}
# Gauges that read exactly 0 when they have failed; a real reservoir is never at 0 bar or 0 degrees.
ZERO_MEANS_MISSING = ["downhole_pressure", "downhole_temperature", "annulus_pressure"]
TARGET = "oil_volume"


def download_if_missing(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(DATA_URL, timeout=120, follow_redirects=True)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep producing days of oil producers, fix sensor dropouts, and return a tidy table plus counts."""
    report = {"raw_rows": len(raw)}
    df = raw[(raw["WELL_TYPE"] == "OP") & (raw["FLOW_KIND"] == "production")].copy()
    report["after_keeping_oil_producers"] = len(df)

    df = df.rename(columns={**SENSOR_COLUMNS, "DATEPRD": "date", "NPD_WELL_BORE_NAME": "well", "BORE_OIL_VOL": TARGET})
    df = df[["date", "well", *SENSOR_COLUMNS.values(), TARGET]]
    for column in [*SENSOR_COLUMNS.values(), TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")  # spreadsheet junk becomes NaN

    df = df[df["on_stream_hours"] > 0]
    report["after_dropping_shut_in_days"] = len(df)
    df = df.dropna(subset=[TARGET])
    df = df[df["on_stream_hours"] <= 24]  # a day has 24 hours; a few rows report 25
    report["after_dropping_bad_targets_and_hours"] = len(df)

    report["zero_readings_set_to_missing"] = {}
    for column in ZERO_MEANS_MISSING:
        zeros = df[column] == 0
        report["zero_readings_set_to_missing"][column] = int(zeros.sum())
        df.loc[zeros, column] = np.nan

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["well", "date"]).drop_duplicates(["well", "date"]).reset_index(drop=True)
    report["final_rows"] = len(df)
    report["wells"] = sorted(df["well"].unique().tolist())
    return df, report


def add_well_test_features(df: pd.DataFrame, test_every_days: int = 7) -> pd.DataFrame:
    """Simulate periodic well tests and attach the most recent one to every day.

    Operators don't meter every well every day; they run a well test every week or so and estimate the
    days in between. Here a test happens every `test_every_days` calendar days per well. Each row gets the
    hourly oil rate and the sensor readings from the latest test strictly before that day, so the model
    never sees the day it is estimating.
    """
    df = df.sort_values(["well", "date"]).copy()
    first_day = df.groupby("well")["date"].transform("min")
    is_test = ((df["date"] - first_day).dt.days % test_every_days) == 0
    df["oil_rate_per_hour"] = df[TARGET] / df["on_stream_hours"]

    test_cols = ["oil_rate_per_hour", "choke_opening_pct", "wellhead_pressure", "tubing_pressure_drop", "downhole_pressure"]
    tests = df[test_cols].where(is_test)
    tests["test_date"] = df["date"].where(is_test)
    # Shift by one row so a test day uses the previous test, then carry forward within each well.
    previous = tests.groupby(df["well"]).shift(1).groupby(df["well"]).ffill()
    df["last_test_rate"] = previous["oil_rate_per_hour"]
    df["days_since_test"] = (df["date"] - previous["test_date"]).dt.days
    for column in test_cols[1:]:
        df[f"{column}_change"] = df[column] - previous[column]
    df = df.drop(columns="oil_rate_per_hour")
    return df.dropna(subset=["last_test_rate"]).reset_index(drop=True)


def load_clean(path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    path = path or download_if_missing()
    df, report = clean(pd.read_excel(path, sheet_name=SHEET))
    df = add_well_test_features(df)
    report["after_requiring_a_previous_well_test"] = len(df)
    return df, report


def time_split(df: pd.DataFrame, cutoff: str = "2015-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future, the way the model would actually be used."""
    cutoff_date = pd.Timestamp(cutoff)
    return df[df["date"] < cutoff_date].copy(), df[df["date"] >= cutoff_date].copy()
