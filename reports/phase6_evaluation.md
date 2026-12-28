# Phase 6 — Final 2018 Evaluation

The model family and LightGBM hyperparameters were selected using 2017 validation only. The final test evaluation then read 2018 once; no 2018 metric was used for tuning or selection. Models were fitted on 2015–2016, matching the project's declared train/validation/test split.

## Test results

| Method | Rows | Coverage | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|---:|---:|
| Ridge linear regression | 8,756 | 100.00% | 2,057.86 | 2,735.79 | 7.11% |
| LightGBM | 8,756 | 100.00% | 1,848.77 | 2,576.69 | 6.36% |
| Same local hour one week earlier | 8,756 | 100.00% | 2,632.25 | 3,803.88 | 9.08% |
| Grid operator forecast | 8,756 | 100.00% | 269.82 | 389.33 | 0.93% |

## Error analysis

`phase6_error_breakdown.csv` reports MAE, RMSE, and MAPE by local hour, calendar month, and Spanish holiday status. `phase6_feature_importance.csv` contains the LightGBM importance ranking. The prediction-level file makes every test comparison auditable.

The operator forecast is included as a benchmark, but its issue timestamp is not present in the source data. Therefore, it is not proof that a 12:00-cutoff model can achieve the same accuracy. The weekly baseline is admissible under the project's cutoff rule.
