"""Compare models, pick one on a validation year, and evaluate it once on unseen future data.

Usage:
    python -m production_estimator.train

Split:
    model selection   expanding-window validation on 2012, 2013 and 2014 (fit on all earlier years each time)
    test              2015 to 2016, used once after refitting the chosen model on 2008 to 2014
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from production_estimator.data import TARGET, load_clean, time_split
from production_estimator.models import FEATURES, build_candidates

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "estimator.joblib"
REPORT_DIR = ROOT / "reports"
VALIDATION_YEARS = [2012, 2013, 2014]


def scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "mae": round(float(mae), 1),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
        "mae_pct_of_mean": round(float(mae / y_true.mean() * 100), 1),
    }


def latency_ms(model, X: pd.DataFrame, n: int = 200) -> float:
    rows = [X.iloc[[i]] for i in range(min(n, len(X)))]
    start = time.perf_counter()
    for row in rows:
        model.predict(row)
    return round((time.perf_counter() - start) / len(rows) * 1000, 2)


def main() -> None:
    df, cleaning = load_clean()
    train, test = time_split(df, "2015-01-01")
    print(f"rows: train={len(train)} test={len(test)}")

    selection = {}
    for name in build_candidates():
        fold_mae = []
        for year in VALIDATION_YEARS:
            past, rest = time_split(train, f"{year}-01-01")
            current, _ = time_split(rest, f"{year + 1}-01-01")
            model = build_candidates()[name].fit(past[FEATURES], past[TARGET])
            fold_mae.append(scores(current[TARGET], model.predict(current[FEATURES]))["mae"])
        selection[name] = {"mae_by_year": dict(zip(VALIDATION_YEARS, fold_mae)), "mean_mae": round(float(np.mean(fold_mae)), 1)}
        print("validation", name, selection[name])
    chosen = min(selection, key=lambda name: selection[name]["mean_mae"])

    results, fitted = [], {}
    for name, model in build_candidates().items():
        start = time.perf_counter()
        model.fit(train[FEATURES], train[TARGET])
        train_seconds = round(time.perf_counter() - start, 1)
        result = {"model": name, **scores(test[TARGET], model.predict(test[FEATURES])), "train_seconds": train_seconds, "latency_ms": latency_ms(model, test[FEATURES])}
        results.append(result)
        fitted[name] = model
        print("test", result)

    model = fitted[chosen]
    test = test.assign(predicted=model.predict(test[FEATURES]))
    train_wells = set(train["well"])
    per_well = [
        {"well": well, "seen_in_training": well in train_wells, "test_days": len(group), **scores(group[TARGET], group["predicted"])}
        for well, group in test.groupby("well")
    ]
    importance = permutation_importance(model, test[FEATURES], test[TARGET], scoring="neg_mean_absolute_error", n_repeats=5, random_state=0)
    importances = sorted(
        ({"feature": f, "mae_increase": round(float(m), 1)} for f, m in zip(FEATURES, importance.importances_mean)),
        key=lambda r: -r["mae_increase"],
    )

    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": chosen, "wells": sorted(train_wells)}, MODEL_PATH)
    write_demo_examples(test)
    metrics = {
        "chosen_model": chosen,
        "split": {"train": "2008-2014", "validation_years": VALIDATION_YEARS, "test": "2015-2016", "rows_test": len(test)},
        "cleaning": cleaning,
        "validation": selection,
        "test": results,
        "per_well_test": per_well,
        "permutation_importance": importances,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_report(metrics)
    print(f"saved {chosen} to {MODEL_PATH}")


def write_demo_examples(test: pd.DataFrame, per_well: int = 2) -> None:
    """Save a few real test-period days (with the measured answer) for the demo page."""
    sample = test.groupby("well").sample(n=per_well, random_state=1)
    keep = ["date", "well", *[c for c in FEATURES if c != "well"], TARGET]
    rows = sample[keep].assign(date=sample["date"].dt.strftime("%Y-%m-%d"))
    rows = rows.astype(object).where(rows.notna(), None)
    (MODEL_PATH.parent / "demo_examples.json").write_text(json.dumps(rows.to_dict(orient="records"), indent=1, default=float))


def write_report(m: dict) -> None:
    lines = [
        f"# Results (test: {m['split']['test']}, {m['split']['rows_test']:,} well-days)",
        "",
        f"Model chosen by mean MAE over validation years {', '.join(map(str, m['split']['validation_years']))}: **{m['chosen_model']}**. The test years were used once, after the choice.",
        "",
        "| Model | Validation MAE by year | Mean validation MAE |",
        "|---|---|---|",
        *[f"| {k} | {', '.join(f'{y}: {v}' for y, v in s['mae_by_year'].items())} | {s['mean_mae']} |" for k, s in m["validation"].items()],
        "",
        "## Test results",
        "",
        "| Model | MAE (Sm3/day) | MAE as % of mean | RMSE | R² | Latency per prediction (ms) | Train time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in m["test"]:
        mark = " (chosen)" if r["model"] == m["chosen_model"] else ""
        lines.append(f"| {r['model']}{mark} | {r['mae']} | {r['mae_pct_of_mean']}% | {r['rmse']} | {r['r2']} | {r['latency_ms']} | {r['train_seconds']} |")
    lines += ["", "## Per well (chosen model)", "", "| Well | Seen in training | Test days | MAE | MAE as % of mean | R² |", "|---|---|---|---|---|---|"]
    for w in m["per_well_test"]:
        lines.append(f"| {w['well']} | {'yes' if w['seen_in_training'] else 'no'} | {w['test_days']} | {w['mae']} | {w['mae_pct_of_mean']}% | {w['r2']} |")
    lines += ["", "## What the model relies on (permutation importance on test)", "", "| Feature | MAE increase when shuffled |", "|---|---|"]
    lines += [f"| {r['feature']} | {r['mae_increase']} |" for r in m["permutation_importance"]]
    c = m["cleaning"]
    lines += [
        "",
        "## Data cleaning",
        "",
        f"- Raw rows: {c['raw_rows']:,}; oil producer rows: {c['after_keeping_oil_producers']:,}; producing days: {c['after_dropping_shut_in_days']:,}; final: {c['final_rows']:,}",
        *[f"- `{k}`: {v:,} zero readings treated as failed gauges (missing)" for k, v in c["zero_readings_set_to_missing"].items()],
    ]
    (REPORT_DIR / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
