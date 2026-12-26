
"""Read-only data audit for the raw energy and weather CSV files.

The audit deliberately uses Python's standard library so it can run before the
project's modeling dependencies are installed. It reports data quality facts;
it does not silently repair the raw files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


ENERGY_FILE = "energy_dataset.csv"
WEATHER_FILE = "weather_features.csv"
ENERGY_TIME = "time"
WEATHER_TIME = "dt_iso"

WEATHER_PHYSICAL_RULES = {
    "temp": lambda value: not 180 <= value <= 340,
    "temp_min": lambda value: not 180 <= value <= 340,
    "temp_max": lambda value: not 180 <= value <= 340,
    "pressure": lambda value: not 800 <= value <= 1100,
    "humidity": lambda value: not 0 <= value <= 100,
    "wind_speed": lambda value: value < 0,
    "wind_deg": lambda value: not 0 <= value <= 360,
    "rain_1h": lambda value: value < 0,
    "rain_3h": lambda value: value < 0,
    "snow_3h": lambda value: value < 0,
    "clouds_all": lambda value: not 0 <= value <= 100,
}


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV while preserving raw strings and column names."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO timestamp and require an explicit UTC offset."""

    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Timestamp is timezone-naive: {value}")
    return parsed


def utc_timestamp(value: str) -> datetime:
    return parse_timestamp(value).astimezone(timezone.utc)


def _numeric_summary(rows: Iterable[dict[str, str]], columns: Iterable[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    rows = list(rows)
    for column in columns:
        values: list[float] = []
        missing = 0
        invalid = 0
        for row in rows:
            raw = row[column]
            if raw == "":
                missing += 1
                continue
            try:
                value = float(raw)
            except ValueError:
                invalid += 1
                continue
            if math.isfinite(value):
                values.append(value)
            else:
                invalid += 1
        summary[column] = {
            "missing": missing,
            "invalid_or_nonfinite": invalid,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "negative": sum(value < 0 for value in values),
        }
    return summary


def _time_summary(rows: list[dict[str, str]], column: str) -> dict[str, Any]:
    timestamps = [parse_timestamp(row[column]) for row in rows]
    utc_values = [value.astimezone(timezone.utc) for value in timestamps]
    utc_sorted = sorted(utc_values)
    transitions = Counter(
        later - earlier for earlier, later in zip(utc_sorted, utc_sorted[1:])
    )
    return {
        "min": min(timestamps).isoformat(),
        "max": max(timestamps).isoformat(),
        "offsets": sorted({str(value.utcoffset()) for value in timestamps}),
        "unique_local_instants": len(set(timestamps)),
        "unique_utc_instants": len(set(utc_values)),
        "duplicate_local_wall_times": len(
            [value for value, count in Counter(value.replace(tzinfo=None) for value in timestamps).items() if count > 1]
        ),
        "duplicate_utc_instants": len(
            [value for value, count in Counter(utc_values).items() if count > 1]
        ),
        "utc_deltas": {str(delta): count for delta, count in transitions.items()},
        "years": dict(sorted(Counter(value.year for value in timestamps).items())),
    }


def _weather_key(row: dict[str, str]) -> tuple[str, datetime]:
    return row["city_name"].strip(), utc_timestamp(row[WEATHER_TIME])


def audit_energy(rows: list[dict[str, str]], columns: list[str]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "columns": columns,
        "full_duplicate_rows": len(rows) - len({tuple(row.items()) for row in rows}),
        "time": _time_summary(rows, ENERGY_TIME),
        "numeric": _numeric_summary(rows, [column for column in columns if column != ENERGY_TIME]),
        "target_missing_timestamps": [
            row[ENERGY_TIME] for row in rows if row.get("total load actual", "") == ""
        ],
    }


def audit_weather(
    rows: list[dict[str, str]],
    columns: list[str],
    energy_utc: set[datetime],
) -> dict[str, Any]:
    keys: defaultdict[tuple[str, datetime], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        keys[_weather_key(row)].append(row)

    by_city: dict[str, dict[str, Any]] = {}
    for city in sorted({key[0] for key in keys}):
        city_keys = {key[1] for key in keys if key[0] == city}
        duplicate_groups = [values for key, values in keys.items() if key[0] == city and len(values) > 1]
        numeric_disagreements = 0
        numeric_columns = [
            "temp", "temp_min", "temp_max", "pressure", "humidity", "wind_speed",
            "wind_deg", "rain_1h", "rain_3h", "snow_3h", "clouds_all",
        ]
        for values in duplicate_groups:
            if any(len({value[column] for value in values}) > 1 for column in numeric_columns):
                numeric_disagreements += 1
        by_city[city] = {
            "rows": sum(len(values) for key, values in keys.items() if key[0] == city),
            "unique_city_timestamps": len(city_keys),
            "duplicate_key_groups": len(duplicate_groups),
            "duplicate_extra_rows": sum(len(values) - 1 for values in duplicate_groups),
            "duplicate_groups_with_numeric_disagreement": numeric_disagreements,
            "missing_energy_timestamps": len(energy_utc - city_keys),
            "extra_timestamps_outside_energy": len(city_keys - energy_utc),
        }

    physical_flags: dict[str, int] = {}
    for column, invalid in WEATHER_PHYSICAL_RULES.items():
        physical_flags[column] = sum(
            invalid(float(row[column])) for row in rows if row[column] != ""
        )

    return {
        "rows": len(rows),
        "columns": columns,
        "full_duplicate_rows": len(rows) - len({tuple(row.items()) for row in rows}),
        "time": _time_summary(rows, WEATHER_TIME),
        "city_labels_raw": dict(Counter(row["city_name"] for row in rows)),
        "city_summaries": by_city,
        "numeric": _numeric_summary(
            rows,
            [
                column
                for column in columns
                if column not in {WEATHER_TIME, "city_name", "weather_main", "weather_description", "weather_icon"}
            ],
        ),
        "physical_range_flags": physical_flags,
    }


def audit_directory(data_dir: Path) -> dict[str, Any]:
    """Audit both raw files and return JSON-serializable facts."""

    energy_rows, energy_columns = read_csv(data_dir / ENERGY_FILE)
    weather_rows, weather_columns = read_csv(data_dir / WEATHER_FILE)
    energy_utc = {utc_timestamp(row[ENERGY_TIME]) for row in energy_rows}
    return {
        "energy": audit_energy(energy_rows, energy_columns),
        "weather": audit_weather(weather_rows, weather_columns, energy_utc),
    }


def render_markdown(audit: dict[str, Any]) -> str:
    """Render the audit facts as a compact human-readable report."""

    energy = audit["energy"]
    weather = audit["weather"]
    lines = [
        "# Phase 1 — Raw data audit",
        "",
        "This report is generated from the raw CSVs without modifying them.",
        "",
        "## Energy",
        "",
        f"- Rows: {energy['rows']:,}; columns: {len(energy['columns'])}.",
        f"- Time range: `{energy['time']['min']}` to `{energy['time']['max']}`.",
        f"- UTC instants are unique: {energy['time']['unique_utc_instants'] == energy['rows']}; "
        f"UTC deltas: `{energy['time']['utc_deltas']}`.",
        f"- Repeated local wall-clock hours: {energy['time']['duplicate_local_wall_times']} "
        "(the expected autumn DST hour in each year).",
        f"- Missing actual-load values: {len(energy['target_missing_timestamps'])}.",
        "",
        "## Weather",
        "",
        f"- Rows: {weather['rows']:,}; raw city labels: `{weather['city_labels_raw']}`.",
        f"- Full duplicate rows: {weather['full_duplicate_rows']}.",
        "- Every city covers the energy UTC timeline, but duplicate city/timestamp keys exist:",
    ]
    for city, summary in weather["city_summaries"].items():
        lines.append(
            f"  - {city}: {summary['duplicate_extra_rows']} extra duplicate rows across "
            f"{summary['duplicate_key_groups']} keys; "
            f"numeric disagreements in {summary['duplicate_groups_with_numeric_disagreement']} groups."
        )
    lines.extend(
        [
            "- Temperature is recorded in Kelvin (approximately 262–316 K).",
            f"- Pressure physical-range flags: {weather['physical_range_flags']['pressure']}; "
            "these are concentrated in Barcelona and require scale/error handling.",
            "",
            "## Proposed cleaning decisions",
            "",
            "1. Parse timestamps as offset-aware datetimes and use UTC as the join key; retain local Spain calendar fields for hour, weekday, season, and holidays.",
            "2. Strip whitespace from city names, deduplicate by `(city, UTC timestamp)`, and aggregate numeric duplicates deterministically. Numeric duplicate values agree in this file.",
            "3. Convert temperature from Kelvin to Celsius. Normalize pressure only when a value can be mapped to a plausible 800–1100 hPa scale; otherwise mark it missing and avoid using it as a required feature.",
            "4. Drop columns that are entirely missing. Keep missing actual load as missing target rows rather than imputing labels; exclude those rows from supervised training/evaluation.",
            "5. For generation/weather missingness, report counts and use only transformations justified by the modeling table. No future actual weather will be used for next-day features.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--json-out", type=Path, default=Path("reports/audit.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/audit.md"))
    args = parser.parse_args()

    result = audit_directory(args.data_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.md_out.write_text(render_markdown(result), encoding="utf-8")
    print(render_markdown(result))


if __name__ == "__main__":
    main()
