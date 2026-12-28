"""Final, one-time 2018 holdout evaluation for the demand forecaster."""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from holidays import country_holidays

from src.baselines import build_validation_baselines
from src.features import FeatureDataset, build_feature_dataset
from src.models import matrix, metrics, train_models
from src.time_rules import as_spain


SELECTED_MODEL = "lightgbm"


def _predict(model, dataset: FeatureDataset, feature_names: list[str]) -> np.ndarray:
    values = matrix(dataset, feature_names)
    if np.isinf(values).any():
        raise ValueError("test feature matrix contains infinite values")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            prediction = np.asarray(model.predict(values), dtype=float)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("model produced a non-finite test prediction")
    return prediction


def _group_metrics(actual: list[float], predicted: np.ndarray, groups: list[str], dimension: str, method: str) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for group in sorted(set(groups)):
        indices = [index for index, value in enumerate(groups) if value == group]
        group_actual = [actual[index] for index in indices]
        group_prediction = predicted[indices]
        values = metrics(group_actual, group_prediction)
        output.append(
            {
                "method": method,
                "dimension": dimension,
                "group": group,
                **values,
            }
        )
    return output


def _breakdowns(dataset: FeatureDataset, predictions: dict[str, np.ndarray]) -> list[dict[str, object]]:
    holiday_dates = set(country_holidays("ES", years={2018}))
    local_times = [as_spain(timestamp) for timestamp in dataset.timestamps]
    dimensions = {
        "hour": [f"{value.hour:02d}" for value in local_times],
        "month": [f"{value.month:02d}" for value in local_times],
        "holiday": ["holiday" if value.date() in holiday_dates else "non_holiday" for value in local_times],
    }
    output: list[dict[str, object]] = []
    for method, prediction in predictions.items():
        for dimension, groups in dimensions.items():
            output.extend(_group_metrics(dataset.targets, prediction, groups, dimension, method))
    return output


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(database_path: Path, output_dir: Path) -> dict[str, object]:
    # These are deliberately fixed: validation selected the model family and
    # hyperparameters; the test set is only read after that decision.
    train = build_feature_dataset(database_path, "2015-01-01", "2016-12-31")
    validation = build_feature_dataset(database_path, "2017-01-01", "2017-12-31")
    fitted = train_models(train, validation)
    test = build_feature_dataset(database_path, "2018-01-01", "2018-12-31")

    model_predictions = {
        "ridge": _predict(fitted["linear"][0], test, fitted["feature_names"]),
        "lightgbm": _predict(fitted["lightgbm"][0], test, fitted["feature_names"]),
    }
    model_metrics = {
        method: metrics(test.targets, prediction)
        for method, prediction in model_predictions.items()
    }

    baseline_rows, baseline_metrics = build_validation_baselines(database_path, "test")
    baseline_by_timestamp = {row["timestamp_utc"]: row for row in baseline_rows}
    for method, column in (
        ("same_hour_last_week", "same_hour_last_week_mw"),
        ("operator", "operator_forecast_mw"),
    ):
        available = [
            (index, baseline_by_timestamp[timestamp][column])
            for index, timestamp in enumerate(test.timestamps)
            if timestamp in baseline_by_timestamp and baseline_by_timestamp[timestamp][column] is not None
        ]
        if not available:
            raise ValueError(f"no usable test predictions for {method}")
        indices = [index for index, _ in available]
        values = np.asarray([float(value) for _, value in available], dtype=float)
        baseline_metrics[method] = {
            **metrics([test.targets[index] for index in indices], values),
            "coverage_pct": 100 * len(indices) / len(test.targets),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    holiday_dates = set(country_holidays("ES", years={2018}))
    payload = {
        "random_seed": 42,
        "train_rows": len(train.targets),
        "validation_rows": len(validation.targets),
        "test_rows_with_features": len(test.targets),
        "selected_model": SELECTED_MODEL,
        "selection_rule": "LightGBM was selected using 2017 validation metrics; no 2018 metric was used for selection.",
        "test_metrics": {
            **model_metrics,
            "same_hour_last_week": baseline_metrics["same_hour_last_week"],
            "operator": baseline_metrics["operator"],
        },
    }
    (output_dir / "phase6_test_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    prediction_rows: list[dict[str, object]] = []
    for index, timestamp in enumerate(test.timestamps):
        local = as_spain(timestamp)
        base = baseline_by_timestamp.get(timestamp, {})
        prediction_rows.append(
            {
                "timestamp_utc": timestamp,
                "timestamp_local": local.isoformat(),
                "local_date": local.date().isoformat(),
                "local_hour": local.hour,
                "month": local.month,
                "is_holiday": int(local.date() in holiday_dates),
                "actual_load_mw": test.targets[index],
                "ridge_prediction_mw": model_predictions["ridge"][index],
                "lightgbm_prediction_mw": model_predictions["lightgbm"][index],
                "same_hour_last_week_mw": base.get("same_hour_last_week_mw"),
                "operator_forecast_mw": base.get("operator_forecast_mw"),
            }
        )
    _write_csv(
        output_dir / "phase6_test_predictions.csv",
        prediction_rows,
        list(prediction_rows[0]),
    )

    breakdowns = _breakdowns(test, model_predictions)
    _write_csv(
        output_dir / "phase6_error_breakdown.csv",
        breakdowns,
        ["method", "dimension", "group", "n", "mae_mw", "rmse_mw", "mape_pct"],
    )
    _write_csv(
        output_dir / "phase6_feature_importance.csv",
        [{"feature": feature, "lightgbm_gain_proxy": importance} for feature, importance in fitted["importance"]],
        ["feature", "lightgbm_gain_proxy"],
    )

    ridge = model_metrics["ridge"]
    lightgbm = model_metrics["lightgbm"]
    weekly = baseline_metrics["same_hour_last_week"]
    operator = baseline_metrics["operator"]
    report = f"""# Phase 6 — Final 2018 Evaluation

The model family and LightGBM hyperparameters were selected using 2017 validation only. The final test evaluation then read 2018 once; no 2018 metric was used for tuning or selection. Models were fitted on 2015–2016, matching the project's declared train/validation/test split.

## Test results

| Method | Rows | Coverage | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|---:|---:|
| Ridge linear regression | {ridge['n']:,} | 100.00% | {ridge['mae_mw']:,.2f} | {ridge['rmse_mw']:,.2f} | {ridge['mape_pct']:.2f}% |
| LightGBM | {lightgbm['n']:,} | 100.00% | {lightgbm['mae_mw']:,.2f} | {lightgbm['rmse_mw']:,.2f} | {lightgbm['mape_pct']:.2f}% |
| Same local hour one week earlier | {weekly['n']:,} | {weekly['coverage_pct']:.2f}% | {weekly['mae_mw']:,.2f} | {weekly['rmse_mw']:,.2f} | {weekly['mape_pct']:.2f}% |
| Grid operator forecast | {operator['n']:,} | {operator['coverage_pct']:.2f}% | {operator['mae_mw']:,.2f} | {operator['rmse_mw']:,.2f} | {operator['mape_pct']:.2f}% |

## Error analysis

`phase6_error_breakdown.csv` reports MAE, RMSE, and MAPE by local hour, calendar month, and Spanish holiday status. `phase6_feature_importance.csv` contains the LightGBM importance ranking. The prediction-level file makes every test comparison auditable.

The operator forecast is included as a benchmark, but its issue timestamp is not present in the source data. Therefore, it is not proof that a 12:00-cutoff model can achieve the same accuracy. The weekly baseline is admissible under the project's cutoff rule.
"""
    (output_dir / "phase6_evaluation.md").write_text(report, encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/processed/spain_demand.sqlite"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    result = evaluate(args.database, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
