"""Leakage-safe baseline forecasts for the Spain demand task."""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean

from src.time_rules import SPAIN_TZ, as_spain, as_utc, assert_features_known_at_cutoff


SPLITS = {
    "train": ("2015-01-01", "2016-12-31"),
    "validation": ("2017-01-01", "2017-12-31"),
    "test": ("2018-01-01", "2018-12-31"),
}


def previous_week_timestamp_utc(target_timestamp: str | datetime) -> datetime:
    """Return the same Spain wall-clock hour seven local calendar days earlier."""

    target_local = as_spain(target_timestamp)
    source_local = datetime(
        (target_local - timedelta(days=7)).year,
        (target_local - timedelta(days=7)).month,
        (target_local - timedelta(days=7)).day,
        target_local.hour,
        target_local.minute,
        target_local.second,
        tzinfo=SPAIN_TZ,
        fold=target_local.fold,
    )
    return source_local.astimezone(timezone.utc)


def _metrics(actual: list[float], predicted: list[float]) -> dict[str, float | int]:
    errors = [prediction - observed for observed, prediction in zip(actual, predicted)]
    absolute = [abs(error) for error in errors]
    squared = [error * error for error in errors]
    percentage = [abs(error) / abs(observed) for observed, error in zip(actual, errors) if observed != 0]
    return {
        "n": len(actual),
        "mae_mw": mean(absolute),
        "rmse_mw": math.sqrt(mean(squared)),
        "mape_pct": 100 * mean(percentage),
    }


def build_validation_baselines(database_path: Path, split: str = "validation") -> tuple[list[dict[str, object]], dict[str, dict[str, float | int]]]:
    """Create baseline predictions for one split without reading later rows."""

    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    start, end = SPLITS[split]
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        current_rows = [
            dict(row)
            for row in connection.execute(
                """
                SELECT timestamp_utc, timestamp_local, local_date, local_hour,
                       actual_load_mw, operator_forecast_mw
                FROM modeling_table
                WHERE local_date BETWEEN ? AND ?
                  AND actual_load_mw IS NOT NULL
                ORDER BY timestamp_utc
                """,
                (start, end),
            )
        ]
        source_keys = [
            previous_week_timestamp_utc(row["timestamp_utc"]).isoformat()
            for row in current_rows
        ]
        actual_by_utc = {}
        if source_keys:
            placeholders = ",".join("?" for _ in source_keys)
            actual_by_utc = {
                row["timestamp_utc"]: row["actual_load_mw"]
                for row in connection.execute(
                    f"SELECT timestamp_utc, actual_load_mw FROM modeling_table "
                    f"WHERE actual_load_mw IS NOT NULL AND timestamp_utc IN ({placeholders})",
                    source_keys,
                )
            }

    predictions: list[dict[str, object]] = []
    for row in current_rows:
        target_utc = as_utc(row["timestamp_utc"])
        source_utc = previous_week_timestamp_utc(target_utc)
        source_key = source_utc.isoformat()
        weekly_prediction = actual_by_utc.get(source_key)
        operator_prediction = row["operator_forecast_mw"]
        if weekly_prediction is not None:
            assert_features_known_at_cutoff(row["timestamp_utc"], [source_key])
        predictions.append(
            {
                "timestamp_utc": row["timestamp_utc"],
                "timestamp_local": row["timestamp_local"],
                "local_date": row["local_date"],
                "local_hour": row["local_hour"],
                "actual_load_mw": row["actual_load_mw"],
                "same_hour_last_week_mw": weekly_prediction,
                "operator_forecast_mw": operator_prediction,
                "source_timestamp_utc": source_key,
            }
        )

    metrics: dict[str, dict[str, float | int]] = {}
    for name in ("same_hour_last_week_mw", "operator_forecast_mw"):
        usable = [row for row in predictions if row[name] is not None]
        metrics[name] = _metrics(
            [float(row["actual_load_mw"]) for row in usable],
            [float(row[name]) for row in usable],
        )
        metrics[name]["coverage_pct"] = 100 * len(usable) / len(predictions) if predictions else 0
    return predictions, metrics


def write_predictions(path: Path, predictions: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp_utc", "timestamp_local", "local_date", "local_hour",
        "actual_load_mw", "same_hour_last_week_mw", "operator_forecast_mw",
        "source_timestamp_utc",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)


def render_report(split: str, metrics: dict[str, dict[str, float | int]]) -> str:
    weekly = metrics["same_hour_last_week_mw"]
    operator = metrics["operator_forecast_mw"]
    return f"""# Phase 4 — Baselines

Baselines were evaluated on the **{split}** split only. The 2018 test split was not used.

## Results

| Baseline | Rows | Coverage | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|---:|---:|
| Same local hour one week earlier | {weekly['n']:,} | {weekly['coverage_pct']:.2f}% | {weekly['mae_mw']:,.2f} | {weekly['rmse_mw']:,.2f} | {weekly['mape_pct']:.2f}% |
| Grid operator forecast | {operator['n']:,} | {operator['coverage_pct']:.2f}% | {operator['mae_mw']:,.2f} | {operator['rmse_mw']:,.2f} | {operator['mape_pct']:.2f}% |

## Interpretation and caveats

- The weekly baseline matches the same **local Spain wall-clock hour** seven local calendar days earlier. This avoids treating a fixed 168 UTC-hour offset as equivalent across daylight-saving transitions.
- Its source actual load is at or before the 12:00 Europe/Madrid issue cutoff, so it is admissible under this project's forecast rule.
- `total load forecast` is the grid operator's forecast supplied in the dataset. The dataset does not include its forecast issue timestamp, so this is a useful benchmark but is not claimed to be issued at the project's 12:00 cutoff.
- The test set was intentionally withheld. Final 2018 baseline and model metrics belong in Phase 6.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/processed/spain_demand.sqlite"))
    parser.add_argument("--split", choices=sorted(SPLITS), default="validation")
    parser.add_argument("--predictions-out", type=Path, default=Path("reports/phase4_validation_baselines.csv"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/phase4_baselines.md"))
    args = parser.parse_args()
    predictions, metrics = build_validation_baselines(args.database, args.split)
    write_predictions(args.predictions_out, predictions)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(render_report(args.split, metrics), encoding="utf-8")
    print(render_report(args.split, metrics))


if __name__ == "__main__":
    main()

