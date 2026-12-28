"""Train regularized linear regression and LightGBM on safe features."""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FeatureDataset, build_feature_dataset


RANDOM_SEED = 42


def matrix(dataset: FeatureDataset, feature_names: list[str]) -> np.ndarray:
    return np.asarray(
        [[float(row.get(name)) if row.get(name) is not None else np.nan for name in feature_names] for row in dataset.rows],
        dtype=float,
    )


def metrics(actual: list[float], predicted: np.ndarray) -> dict[str, float | int]:
    observed = np.asarray(actual, dtype=float)
    errors = predicted - observed
    return {
        "n": int(len(observed)),
        "mae_mw": float(np.mean(np.abs(errors))),
        "rmse_mw": float(np.sqrt(np.mean(errors**2))),
        "mape_pct": float(100 * np.mean(np.abs(errors) / np.abs(observed))),
    }


def train_models(train: FeatureDataset, validation: FeatureDataset):
    names = train.feature_names
    x_train, x_validation = matrix(train, names), matrix(validation, names)
    y_train = np.asarray(train.targets)

    linear = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        # Scaling keeps the least-squares solve numerically stable because
        # demand is measured in MW while calendar indicators are 0/1.
        ("scaler", StandardScaler()),
        # Ridge remains a linear model, but the small penalty makes correlated
        # lag coefficients stable and reproducible.
        ("model", Ridge(alpha=1.0)),
    ])
    if np.isinf(x_train).any() or np.isinf(x_validation).any():
        raise ValueError("feature matrix contains infinite values before imputation")
    # NumPy 2.0 on some macOS BLAS builds emits spurious matmul warnings for
    # finite arrays; the explicit checks above and prediction check keep this
    # suppression narrow and fail loudly if the data are actually invalid.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        linear.fit(x_train, y_train)
        linear_prediction = linear.predict(x_validation)
    if not np.isfinite(linear_prediction).all():
        raise FloatingPointError("linear model produced a non-finite prediction")

    # Import inside the function so the rest of the project remains usable on
    # machines that have not installed the native OpenMP runtime yet.
    from lightgbm import LGBMRegressor

    lightgbm = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=RANDOM_SEED,
                n_jobs=1,
                verbosity=-1,
                force_col_wise=True,
                deterministic=True,
            ),
        ),
    ])
    lightgbm.fit(x_train, y_train)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
            category=UserWarning,
        )
        lightgbm_prediction = lightgbm.predict(x_validation)
    importance = sorted(
        zip(names, lightgbm.named_steps["model"].feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "feature_names": names,
        "linear": (linear, metrics(validation.targets, linear_prediction)),
        "lightgbm": (lightgbm, metrics(validation.targets, lightgbm_prediction)),
        "importance": importance,
    }


def write_outputs(result, output_dir: Path, train: FeatureDataset, validation: FeatureDataset) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    linear_metrics = result["linear"][1]
    lgbm_metrics = result["lightgbm"][1]
    payload = {
        "random_seed": RANDOM_SEED,
        "train_rows": len(train.targets),
        "validation_rows": len(validation.targets),
        "feature_count": len(result["feature_names"]),
        "linear_regression": linear_metrics,
        "lightgbm": lgbm_metrics,
    }
    (output_dir / "phase5_validation_models.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "phase5_feature_importance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature", "lightgbm_gain_proxy"])
        writer.writerows(result["importance"])
    report = f"""# Phase 5 — Models

Training used **{len(train.targets):,}** rows from 2015–2016. Validation used **{len(validation.targets):,}** rows from 2017. The 2018 test set was not loaded.

## Features

- Spain-local calendar features: reference-coded hour, weekday, and month indicators, holiday, daylight-saving flag, and cyclic day-of-year terms. Reference levels keep the linear design identifiable.
- Safe demand lags measured backward from the previous day's local 12:00 cutoff: 0, 1, 24, 48, and 168 hours, plus the same local hour one week earlier.
- Safe weather observations at the cutoff and 24 hours before it: temperature, humidity, wind speed, and pressure.
- Heating degree, cooling degree, and squared cooling degree features using an 18°C reference.
- Every feature source timestamp was checked to be at or before the target's 12:00 Europe/Madrid cutoff.

## Validation results

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Ridge linear regression | {linear_metrics['mae_mw']:,.2f} | {linear_metrics['rmse_mw']:,.2f} | {linear_metrics['mape_pct']:.2f}% |
| LightGBM | {lgbm_metrics['mae_mw']:,.2f} | {lgbm_metrics['rmse_mw']:,.2f} | {lgbm_metrics['mape_pct']:.2f}% |

The baselines remain in `phase4_baselines.md`; model selection is based on validation only. Final 2018 comparisons belong in Phase 6.

LightGBM improves on the admissible same-hour-last-week baseline (Phase 4 MAE **2,627.20 MW**) but does not beat the supplied grid-operator forecast (MAE **314.14 MW**). That operator forecast has no documented issue timestamp in the CSV, so it may use information unavailable at this project's 12:00 cutoff; it is retained as a reference benchmark, not treated as an apples-to-apples model comparison. The leading LightGBM importance values are the same-hour-last-week demand, annual seasonality terms, and recent demand lags; the full ranked table is in `phase5_feature_importance.csv`.
"""
    (output_dir / "phase5_models.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/processed/spain_demand.sqlite"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    train = build_feature_dataset(args.database, "2015-01-01", "2016-12-31")
    validation = build_feature_dataset(args.database, "2017-01-01", "2017-12-31")
    result = train_models(train, validation)
    write_outputs(result, args.output_dir, train, validation)
    print((args.output_dir / "phase5_models.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

