# Results (test: 2015-2016, 2,574 well-days)

Model chosen by mean MAE over validation years 2012, 2013, 2014: **well_test_boosting_correction**. The test years were used once, after the choice.

| Model | Validation MAE by year | Mean validation MAE |
|---|---|---|
| last_well_test | 2012: 68.1, 2013: 57.0, 2014: 46.5 | 57.2 |
| sensor_only_boosting | 2012: 522.2, 2013: 362.8, 2014: 607.3 | 497.4 |
| well_test_linear_correction | 2012: 69.2, 2013: 57.4, 2014: 43.5 | 56.7 |
| well_test_boosting_correction | 2012: 58.4, 2013: 52.8, 2014: 40.3 | 50.5 |

## Test results

| Model | MAE (Sm3/day) | MAE as % of mean | RMSE | R² | Latency per prediction (ms) | Train time (s) |
|---|---|---|---|---|---|---|
| last_well_test | 41.7 | 9.2% | 116.1 | 0.923 | 0.05 | 0.0 |
| sensor_only_boosting | 445.9 | 98.0% | 588.8 | -0.983 | 5.15 | 0.7 |
| well_test_linear_correction | 39.0 | 8.6% | 103.6 | 0.939 | 1.85 | 0.0 |
| well_test_boosting_correction (chosen) | 41.8 | 9.2% | 141.7 | 0.885 | 3.19 | 0.1 |

## Per well (chosen model)

| Well | Seen in training | Test days | MAE | MAE as % of mean | R² |
|---|---|---|---|---|---|
| 15/9-F-1 C | yes | 231 | 110.3 | 34.2% | 0.21 |
| 15/9-F-11 | yes | 613 | 79.3 | 7.7% | 0.677 |
| 15/9-F-12 | yes | 584 | 25.3 | 6.0% | 0.89 |
| 15/9-F-14 | yes | 556 | 8.2 | 4.5% | 0.94 |
| 15/9-F-15 D | yes | 470 | 22.2 | 13.0% | 0.003 |
| 15/9-F-5 | no | 120 | 30.0 | 9.4% | -5.594 |

## What the model relies on (permutation importance on test)

| Feature | MAE increase when shuffled |
|---|---|
| last_test_rate | 368.6 |
| on_stream_hours | 12.1 |
| choke_opening_pct_change | 4.0 |
| days_since_test | 1.2 |
| well | 0.0 |
| downhole_pressure | 0.0 |
| downhole_temperature | 0.0 |
| tubing_pressure_drop | 0.0 |
| annulus_pressure | 0.0 |
| choke_opening_pct | 0.0 |
| wellhead_pressure | 0.0 |
| wellhead_temperature | 0.0 |
| choke_pressure_drop | 0.0 |
| tubing_pressure_drop_change | -0.9 |
| wellhead_pressure_change | -1.2 |
| downhole_pressure_change | -1.5 |

## Data cleaning

- Raw rows: 15,634; oil producer rows: 9,143; producing days: 8,011; final: 7,998
- `downhole_pressure`: 1,921 zero readings treated as failed gauges (missing)
- `downhole_temperature`: 1,921 zero readings treated as failed gauges (missing)
- `annulus_pressure`: 855 zero readings treated as failed gauges (missing)
