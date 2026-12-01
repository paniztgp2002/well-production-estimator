# Well Production Estimator

A virtual flow meter: an API that estimates how much oil a well produced today, from its sensor readings and its most recent well test, so operators don't need a physical meter on every well every day.

Built on real daily production data from the Equinor Volve field in the North Sea (2008 to 2016, 6 producing wells, about 8,000 well-days).

**Live demo:** https://well-production-estimator.onrender.com · **API docs:** https://well-production-estimator.onrender.com/docs

## The problem

Offshore operators measure each well's oil rate with a **well test** every week or so. Between tests, they estimate daily production per well, which matters for allocation, reporting and spotting problems early. The question:

> Can sensors (pressures, temperatures, choke opening) give a better daily estimate than just reusing the last well test?

## What I found

1. **Mapping sensors straight to oil volume fails.** A gradient boosting model trained on sensors alone looks fine on past years but scores R² = -0.98 on 2015 to 2016. Production declines and water rises over the field's life, so the relationship between pressure and oil drifts. A random split would have hidden this; the time-based split exposed it.
2. **The last well test is a strong baseline.** Reusing the last test rate (times hours on stream) is off by 9.2% on average.
3. **Learning a correction to the last test works better than learning the volume.** The model predicts a correction factor from how the choke and pressures changed since the test. It beat the baseline in all three validation years (mean error 50.5 vs 57.2 Sm3/day, 12% lower).
4. **On the future test years, the gain disappeared.** The chosen model tied the baseline on MAE (41.8 vs 41.7) and had a higher RMSE. A simpler linear correction did best on test (MAE 39.0, R² 0.939), but it wasn't the one chosen on validation, so I report it rather than switch to it after seeing the test set.

## Results

All numbers come from `python -m production_estimator.train`; the full report is in `reports/results.md`.

**Model selection:** expanding-window validation on 2012, 2013 and 2014 (each year predicted from all earlier years). **Test:** 2015 to 2016, 2,574 well-days, used once.

| Model | Mean validation MAE | Test MAE (Sm3/day) | Test MAE % of mean | Test R² |
|---|---|---|---|---|
| Last well test (baseline) | 57.2 | 41.7 | 9.2% | 0.923 |
| Sensors only, gradient boosting | 497.4 | 445.9 | 98.0% | -0.983 |
| Last test + linear correction | 56.7 | **39.0** | **8.6%** | **0.939** |
| Last test + boosting correction (chosen) | **50.5** | 41.8 | 9.2% | 0.885 |

**Per well**, the chosen model is within 4.5% to 13% for four of the six wells. Well F-1 C is the weak spot (34% error): in 2015 to 2016 its production changed by 22% from one day to the next on average, versus 4% to 8% for the other wells, and a weekly test can't keep up with that. Well F-5 only started producing in 2016 and was never in the training data; the model still landed within 9.4% because it works from that well's own tests.

## Messy data, and how it was handled

- **Dead gauges report 0, not missing.** 1,921 days had downhole pressure and temperature of exactly 0 (a reservoir is never at 0 bar). These were set to missing, and the models handle missing values directly.
- **Spreadsheet junk.** Some cells hold text like `1300.07+U2:X135`; these become missing instead of crashing the load.
- **Mixed rows.** Injectors, shut-in days and rows reporting 25 hours in a day are dropped (15,634 raw rows to 7,998).
- **No leakage.** Gas and water volumes are measured together with oil, so they are not used as inputs. Each day only sees well tests strictly before it (there's a test for this).

## Trade-offs I made

- **Time-based split instead of a random split.** Slower to look good, but it's how the model would actually be used, and it's what revealed the drift.
- **Anchor to the well test.** Predicting a correction factor instead of the raw volume keeps the estimate tied to the latest real measurement.
- **Report what happened, not what looks best.** The test set was used once. If I were shipping this, I'd run the linear correction and the baseline side by side on new data for a few months before trusting either, and retrain as new tests arrive.

## What I'd improve next

- Use the real well-test schedule instead of a simulated weekly test.
- Flag days where the correction factor is far from 1, as a sign a well needs a new test.
- Add uncertainty (prediction intervals), so operators know when to trust the estimate.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m production_estimator.train   # downloads the data, compares models, writes reports/
pytest -q
uvicorn production_estimator.api:app --reload   # open http://localhost:8000
```

Or with Docker:

```bash
docker build -t well-production-estimator .
docker run -p 8000:8000 well-production-estimator
```

## Example

```bash
curl -X POST localhost:8000/estimate -H "Content-Type: application/json" -d '{
  "well": "15/9-F-12", "on_stream_hours": 24,
  "choke_opening_pct": 60, "wellhead_pressure": 30, "tubing_pressure_drop": 190,
  "last_test": {"oil_rate_per_hour": 20, "days_ago": 3, "choke_opening_pct": 60, "wellhead_pressure": 31, "tubing_pressure_drop": 188}
}'
```

Returns the model estimate, the last-test-only estimate, the correction factor and whether the well was seen in training.

## Project layout

```
src/production_estimator/
  data.py     download, clean, simulate well tests, time-based split
  models.py   baseline, sensor-only model, well-test correction models
  train.py    model selection, one-time test evaluation, reports
  api.py      FastAPI service
static/       demo page
tests/        API, cleaning and leakage tests
```

Data: Volve field production data, released by Equinor and the Volve licence partners under the Equinor Open Data Licence. The data is downloaded at runtime and not included in this repository.
