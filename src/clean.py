"""Create a cleaned, timezone-aware SQLite modeling table from raw CSVs.

The raw CSVs are never modified. Weather is deduplicated by city and UTC hour,
then combined with a transparent equal-weight mean across the five cities. The
resulting table includes same-hour observed weather for audit and exploration;
future feature code must shift weather to the issue-time cutoff using
``src.time_rules`` rather than using target-hour weather directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Iterable
from zoneinfo import ZoneInfo

from src.time_rules import SPAIN_TZ, as_utc, as_spain


ENERGY_FILE = "energy_dataset.csv"
WEATHER_FILE = "weather_features.csv"
NUMERIC_WEATHER_COLUMNS = (
    "temp", "temp_min", "temp_max", "pressure", "humidity", "wind_speed",
    "wind_deg", "rain_1h", "rain_3h", "snow_3h", "clouds_all",
)


def _iso_utc(value: str | datetime) -> str:
    return as_utc(value).isoformat()


def _iso_local(value: str | datetime) -> str:
    return as_spain(value).isoformat()


def _number(value: str) -> float | None:
    if value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def clean_pressure_hpa(value: str) -> float | None:
    """Return pressure in hPa when a plausible power-of-ten correction exists."""

    parsed = _number(value)
    if parsed is None:
        return None
    for divisor in (1, 10, 100, 1000, 10000):
        candidate = parsed / divisor
        if 800 <= candidate <= 1100:
            return candidate
    return None


def _clean_weather_value(column: str, value: str) -> float | None:
    parsed = _number(value)
    if parsed is None:
        return None
    if column == "temp" or column in {"temp_min", "temp_max"}:
        return parsed - 273.15
    if column == "pressure":
        return clean_pressure_hpa(value)
    if column == "humidity" or column == "clouds_all":
        return parsed if 0 <= parsed <= 100 else None
    if column == "wind_speed" or column in {"rain_1h", "rain_3h", "snow_3h"}:
        return parsed if parsed >= 0 else None
    if column == "wind_deg":
        return parsed if 0 <= parsed <= 360 else None
    return parsed


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return fmean(present) if present else None


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def deduplicate_weather(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Clean and deterministically aggregate duplicate city/UTC-hour records."""

    groups: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["city_name"].strip(), _iso_utc(row["dt_iso"]))
        groups[key].append(row)

    cleaned: list[dict[str, object]] = []
    for (city, timestamp_utc), values in sorted(groups.items()):
        result: dict[str, object] = {
            "timestamp_utc": timestamp_utc,
            "timestamp_local": _iso_local(timestamp_utc),
            "city_name": city,
        }
        for column in NUMERIC_WEATHER_COLUMNS:
            result[column] = _mean(
                _clean_weather_value(column, row.get(column, "")) for row in values
            )
        for column in ("weather_id", "weather_main", "weather_description", "weather_icon"):
            result[column] = next((row.get(column, "") for row in values if row.get(column, "") != ""), "")
        cleaned.append(result)
    return cleaned


def _season(month: int) -> str:
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
            6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}[month]


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        DROP TABLE IF EXISTS energy_raw;
        DROP TABLE IF EXISTS weather_raw;
        DROP TABLE IF EXISTS weather_city_hourly;
        DROP TABLE IF EXISTS modeling_table;
        CREATE TABLE energy_raw (
            row_id INTEGER PRIMARY KEY,
            timestamp_raw TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL UNIQUE,
            timestamp_local TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE weather_raw (
            row_id INTEGER PRIMARY KEY,
            timestamp_raw TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            city_name TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE weather_city_hourly (
            timestamp_utc TEXT NOT NULL,
            timestamp_local TEXT NOT NULL,
            city_name TEXT NOT NULL,
            temp_c REAL,
            temp_min_c REAL,
            temp_max_c REAL,
            pressure_hpa REAL,
            humidity_pct REAL,
            wind_speed REAL,
            wind_deg REAL,
            rain_1h REAL,
            rain_3h REAL,
            snow_3h REAL,
            clouds_pct REAL,
            PRIMARY KEY (timestamp_utc, city_name)
        );
        CREATE TABLE modeling_table (
            timestamp_utc TEXT PRIMARY KEY,
            timestamp_local TEXT NOT NULL,
            local_date TEXT NOT NULL,
            local_hour INTEGER NOT NULL,
            weekday INTEGER NOT NULL,
            is_weekend INTEGER NOT NULL,
            month INTEGER NOT NULL,
            season TEXT NOT NULL,
            actual_load_mw REAL,
            operator_forecast_mw REAL,
            weather_city_count INTEGER NOT NULL,
            weather_temp_c_mean REAL,
            weather_temp_c_min REAL,
            weather_temp_c_max REAL,
            weather_humidity_pct_mean REAL,
            weather_wind_speed_mean REAL,
            weather_pressure_hpa_mean REAL
        );
        CREATE INDEX idx_modeling_local_date ON modeling_table(local_date);
        CREATE INDEX idx_weather_city_hourly_city_time ON weather_city_hourly(city_name, timestamp_utc);
        """
    )


def build_database(data_dir: Path, output_path: Path) -> dict[str, int | float | str]:
    """Build the SQLite database and return reproducible summary counts."""

    energy_rows, _ = read_rows(data_dir / ENERGY_FILE)
    weather_rows, _ = read_rows(data_dir / WEATHER_FILE)
    weather_clean = deduplicate_weather(weather_rows)
    by_time: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for row in weather_clean:
        by_time[str(row["timestamp_utc"])].append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(output_path) as connection:
        _create_schema(connection)
        connection.executemany(
            "INSERT INTO energy_raw VALUES (?, ?, ?, ?, ?)",
            [
                (
                    index,
                    row["time"],
                    _iso_utc(row["time"]),
                    _iso_local(row["time"]),
                    json.dumps(row, sort_keys=True),
                )
                for index, row in enumerate(energy_rows, start=1)
            ],
        )
        connection.executemany(
            "INSERT INTO weather_raw VALUES (?, ?, ?, ?, ?)",
            [
                (index, row["dt_iso"], _iso_utc(row["dt_iso"]), row["city_name"].strip(), json.dumps(row, sort_keys=True))
                for index, row in enumerate(weather_rows, start=1)
            ],
        )
        connection.executemany(
            """INSERT INTO weather_city_hourly VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    row["timestamp_utc"], row["timestamp_local"], row["city_name"],
                    row["temp"], row["temp_min"], row["temp_max"], row["pressure"],
                    row["humidity"], row["wind_speed"], row["wind_deg"], row["rain_1h"],
                    row["rain_3h"], row["snow_3h"], row["clouds_all"],
                )
                for row in weather_clean
            ],
        )

        modeling_values = []
        for row in energy_rows:
            timestamp_utc = _iso_utc(row["time"])
            local = as_spain(row["time"])
            weather = by_time.get(timestamp_utc, [])
            actual = _number(row.get("total load actual", ""))
            operator_forecast = _number(row.get("total load forecast", ""))
            modeling_values.append(
                (
                    timestamp_utc, local.isoformat(), local.date().isoformat(), local.hour,
                    local.weekday(), int(local.weekday() >= 5), local.month, _season(local.month),
                    actual, operator_forecast, len(weather),
                    _mean(row.get("temp") for row in weather),
                    min((row["temp"] for row in weather if row.get("temp") is not None), default=None),
                    max((row["temp"] for row in weather if row.get("temp") is not None), default=None),
                    _mean(row.get("humidity") for row in weather),
                    _mean(row.get("wind_speed") for row in weather),
                    _mean(row.get("pressure") for row in weather),
                )
            )
        connection.executemany(
            "INSERT INTO modeling_table VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            modeling_values,
        )
        summary = {
            "energy_rows": connection.execute("SELECT COUNT(*) FROM energy_raw").fetchone()[0],
            "weather_raw_rows": connection.execute("SELECT COUNT(*) FROM weather_raw").fetchone()[0],
            "weather_city_hourly_rows": connection.execute("SELECT COUNT(*) FROM weather_city_hourly").fetchone()[0],
            "modeling_rows": connection.execute("SELECT COUNT(*) FROM modeling_table").fetchone()[0],
            "weather_duplicate_rows_removed": len(weather_rows) - len(weather_clean),
            "cities": connection.execute("SELECT COUNT(DISTINCT city_name) FROM weather_city_hourly").fetchone()[0],
            "modeling_rows_with_five_cities": connection.execute("SELECT COUNT(*) FROM modeling_table WHERE weather_city_count = 5").fetchone()[0],
            "missing_actual_load": connection.execute("SELECT COUNT(*) FROM modeling_table WHERE actual_load_mw IS NULL").fetchone()[0],
            "missing_clean_pressure": connection.execute("SELECT COUNT(*) FROM weather_city_hourly WHERE pressure_hpa IS NULL").fetchone()[0],
        }
    return summary


def render_summary(summary: dict[str, int | float | str]) -> str:
    return "\n".join(
        [
            "# Phase 2 — SQLite cleaning pipeline",
            "",
            "The raw CSVs remain unchanged. `data/processed/spain_demand.sqlite` contains the raw payloads, cleaned city-hour weather, and a one-row-per-energy-hour modeling table.",
            "",
            "## Decisions",
            "",
            "- Parsed source timestamps as offset-aware datetimes, joined on UTC, and derived Spain calendar fields in `Europe/Madrid`.",
            "- Stripped the leading space from Barcelona and deduplicated weather by `(city, UTC hour)`; duplicate numeric measurements were combined by their mean.",
            "- Converted temperatures from Kelvin to Celsius. Pressure was retained in hPa only when a power-of-ten normalization produced a plausible 800–1100 hPa value; otherwise it is null.",
            "- Used an equal-weight mean across the five cities because the source provides no population or grid-zone weights. This is transparent and reproducible, but it is a proxy rather than a claim about national load allocation.",
            "- Same-hour observed weather is stored for audit and exploration only. Forecast features must use only weather timestamps at or before the local 12:00 issue cutoff; the cutoff test is in `tests/test_time_rules.py`.",
            "",
            "## Output facts",
            "",
            f"- Energy rows: {summary['energy_rows']:,}.",
            f"- Raw weather rows: {summary['weather_raw_rows']:,}; cleaned city-hour rows: {summary['weather_city_hourly_rows']:,}.",
            f"- Duplicate weather rows removed: {summary['weather_duplicate_rows_removed']:,}.",
            f"- Cities: {summary['cities']}; modeling rows with all five cities: {summary['modeling_rows_with_five_cities']:,} / {summary['modeling_rows']:,}.",
            f"- Missing actual-load rows retained for audit: {summary['missing_actual_load']:,}.",
            f"- Clean pressure values left null: {summary['missing_clean_pressure']:,}.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/spain_demand.sqlite"))
    parser.add_argument("--summary-out", type=Path, default=Path("reports/phase2_summary.md"))
    args = parser.parse_args()
    summary = build_database(args.data_dir, args.output)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(render_summary(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

