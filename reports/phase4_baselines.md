# Phase 4 — Baselines

Baselines were evaluated on the **validation** split only. The 2018 test split was not used.

## Results

| Baseline | Rows | Coverage | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|---:|---:|
| Same local hour one week earlier | 8,756 | 99.98% | 2,627.20 | 3,748.14 | 9.20% |
| Grid operator forecast | 8,758 | 100.00% | 314.14 | 430.14 | 1.08% |

## Interpretation and caveats

- The weekly baseline matches the same **local Spain wall-clock hour** seven local calendar days earlier. This avoids treating a fixed 168 UTC-hour offset as equivalent across daylight-saving transitions.
- Its source actual load is at or before the 12:00 Europe/Madrid issue cutoff, so it is admissible under this project's forecast rule.
- `total load forecast` is the grid operator's forecast supplied in the dataset. The dataset does not include its forecast issue timestamp, so this is a useful benchmark but is not claimed to be issued at the project's 12:00 cutoff.
- The test set was intentionally withheld. Final 2018 baseline and model metrics belong in Phase 6.
