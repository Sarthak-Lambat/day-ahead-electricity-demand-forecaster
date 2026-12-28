# Phase 5 — Models

Training used **17,151** rows from 2015–2016. Validation used **8,660** rows from 2017. The 2018 test set was not loaded.

## Features

- Spain-local calendar features: reference-coded hour, weekday, and month indicators, holiday, daylight-saving flag, and cyclic day-of-year terms. Reference levels keep the linear design identifiable.
- Safe demand lags measured backward from the previous day's local 12:00 cutoff: 0, 1, 24, 48, and 168 hours, plus the same local hour one week earlier.
- Safe weather observations at the cutoff and 24 hours before it: temperature, humidity, wind speed, and pressure.
- Heating degree, cooling degree, and squared cooling degree features using an 18°C reference.
- Every feature source timestamp was checked to be at or before the target's 12:00 Europe/Madrid cutoff.

## Validation results

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Ridge linear regression | 2,075.45 | 2,764.46 | 7.30% |
| LightGBM | 1,916.65 | 2,626.38 | 6.73% |

The baselines remain in `phase4_baselines.md`; model selection is based on validation only. Final 2018 comparisons belong in Phase 6.

LightGBM improves on the admissible same-hour-last-week baseline (Phase 4 MAE **2,627.20 MW**) but does not beat the supplied grid-operator forecast (MAE **314.14 MW**). That operator forecast has no documented issue timestamp in the CSV, so it may use information unavailable at this project's 12:00 cutoff; it is retained as a reference benchmark, not treated as an apples-to-apples model comparison. The leading LightGBM importance values are the same-hour-last-week demand, annual seasonality terms, and recent demand lags; the full ranked table is in `phase5_feature_importance.csv`.
