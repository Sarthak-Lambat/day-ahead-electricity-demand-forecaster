"""Leakage-safe feature construction for the day-ahead forecast."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from holidays import country_holidays

from src.baselines import previous_week_timestamp_utc
from src.time_rules import SPAIN_TZ, as_spain, as_utc, assert_features_known_at_cutoff, forecast_cutoff


LAG_HOURS = (0, 1, 24, 48, 168)
WEATHER_LAG_HOURS = (0, 24)


@dataclass
class FeatureDataset:
    rows: list[dict[str, float | int | str | None]]
    targets: list[float]
    timestamps: list[str]
    source_timestamps: list[list[str]]
    feature_names: list[str]


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def _load_rows(database_path: Path, start_date: str, end_date: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    start_local = datetime.fromisoformat(start_date).date()
    end_local = datetime.fromisoformat(end_date).date()
    maximum_cutoff = datetime.combine(end_local - timedelta(days=1), time(12), tzinfo=SPAIN_TZ).astimezone(timezone.utc)
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        targets = [
            dict(row)
            for row in connection.execute(
                """
                SELECT timestamp_utc, timestamp_local, local_date, local_hour,
                       weekday, month, season, actual_load_mw
                FROM modeling_table
                WHERE local_date BETWEEN ? AND ?
                  AND actual_load_mw IS NOT NULL
                ORDER BY timestamp_utc
                """,
                (start_date, end_date),
            )
        ]
        source_rows = [
            dict(row)
            for row in connection.execute(
                """
                SELECT timestamp_utc, timestamp_local, actual_load_mw,
                       weather_temp_c_mean, weather_humidity_pct_mean,
                       weather_wind_speed_mean, weather_pressure_hpa_mean
                FROM modeling_table
                WHERE timestamp_utc <= ?
                """,
                (maximum_cutoff.isoformat(),),
            )
        ]
    return targets, {row["timestamp_utc"]: row for row in source_rows}


def _one_hot(values: dict[str, float | int | str | None], prefix: str, value: str | int, choices: range | tuple[str, ...]) -> None:
    for choice in choices:
        values[f"{prefix}_{choice}"] = int(str(choice) == str(value))


def build_feature_dataset(database_path: Path, start_date: str, end_date: str) -> FeatureDataset:
    """Build rows whose every source timestamp is at or before the cutoff."""

    targets, by_utc = _load_rows(database_path, start_date, end_date)
    holiday_dates = set(country_holidays("ES", years=range(int(start_date[:4]), int(end_date[:4]) + 1)))
    feature_rows: list[dict[str, float | int | str | None]] = []
    targets_out: list[float] = []
    timestamps: list[str] = []
    source_timestamps: list[list[str]] = []

    for target in targets:
        target_utc = as_utc(target["timestamp_utc"])
        target_local = as_spain(target_utc)
        cutoff_utc = forecast_cutoff(target_utc).astimezone(timezone.utc)
        sources: list[str] = []
        features: dict[str, float | int | str | None] = {}

        def source_at(timestamp: datetime, column: str) -> float | None:
            key = timestamp.astimezone(timezone.utc).isoformat()
            sources.append(key)
            row = by_utc.get(key)
            value = None if row is None else row.get(column)
            return None if value is None else float(value)

        demand_values = {}
        for lag in LAG_HOURS:
            demand_values[lag] = source_at(cutoff_utc - timedelta(hours=lag), "actual_load_mw")
        weekly_source = previous_week_timestamp_utc(target_utc)
        sources.append(weekly_source.isoformat())
        weekly_value = by_utc.get(weekly_source.isoformat(), {}).get("actual_load_mw")
        weekly_value = None if weekly_value is None else float(weekly_value)

        # Current demand at the cutoff is essential. Missing source demand is
        # not imputed because imputing it would hide a data-availability issue.
        if any(value is None for value in demand_values.values()) or weekly_value is None:
            continue

        for lag, value in demand_values.items():
            features[f"demand_cutoff_lag_{lag}h_mw"] = value
        features["demand_same_hour_last_week_mw"] = weekly_value

        weather_values = {}
        for lag in WEATHER_LAG_HOURS:
            source_time = cutoff_utc - timedelta(hours=lag)
            weather_values[lag] = {
                "temp_c": source_at(source_time, "weather_temp_c_mean"),
                "humidity_pct": source_at(source_time, "weather_humidity_pct_mean"),
                "wind_speed": source_at(source_time, "weather_wind_speed_mean"),
                "pressure_hpa": source_at(source_time, "weather_pressure_hpa_mean"),
            }
        for lag, weather in weather_values.items():
            suffix = "cutoff" if lag == 0 else f"cutoff_lag_{lag}h"
            for name, value in weather.items():
                features[f"weather_{name}_{suffix}"] = value

        cutoff_temperature = weather_values[0]["temp_c"]
        features["heating_degree_cutoff"] = None if cutoff_temperature is None else max(18.0 - cutoff_temperature, 0.0)
        features["cooling_degree_cutoff"] = None if cutoff_temperature is None else max(cutoff_temperature - 18.0, 0.0)
        features["cooling_degree_cutoff_squared"] = None if cutoff_temperature is None else max(cutoff_temperature - 18.0, 0.0) ** 2

        features.update(
            {
                "is_holiday": int(target_local.date() in holiday_dates),
                "is_dst": int(bool(target_local.dst())),
                "day_of_year_sin": __import__("math").sin(2 * __import__("math").pi * target_local.timetuple().tm_yday / 366),
                "day_of_year_cos": __import__("math").cos(2 * __import__("math").pi * target_local.timetuple().tm_yday / 366),
            }
        )
        # Drop one reference level from each categorical family so ordinary
        # linear regression does not receive redundant indicator columns.
        _one_hot(features, "hour", target_local.hour, range(1, 24))
        _one_hot(features, "weekday", target_local.weekday(), range(1, 7))
        _one_hot(features, "month", target_local.month, range(2, 13))

        assert_features_known_at_cutoff(target_utc, sources)
        feature_rows.append(features)
        targets_out.append(float(target["actual_load_mw"]))
        timestamps.append(target["timestamp_utc"])
        source_timestamps.append(sources)

    feature_names = sorted({name for row in feature_rows for name in row})
    for row in feature_rows:
        for name in feature_names:
            row.setdefault(name, 0)
    return FeatureDataset(feature_rows, targets_out, timestamps, source_timestamps, feature_names)

