# Phase 1 — Raw data audit

This report is generated from the raw CSVs without modifying them.

## Energy

- Rows: 35,064; columns: 29.
- Time range: `2015-01-01T00:00:00+01:00` to `2018-12-31T23:00:00+01:00`.
- UTC instants are unique: True; UTC deltas: `{'1:00:00': 35063}`.
- Repeated local wall-clock hours: 4 (the expected autumn DST hour in each year).
- Missing actual-load values: 36.

## Weather

- Rows: 178,396; raw city labels: `{'Valencia': 35145, 'Madrid': 36267, 'Bilbao': 35951, ' Barcelona': 35476, 'Seville': 35557}`.
- Full duplicate rows: 21.
- Every city covers the energy UTC timeline, but duplicate city/timestamp keys exist:
  - Barcelona: 412 extra duplicate rows across 393 keys; numeric disagreements in 0 groups.
  - Bilbao: 887 extra duplicate rows across 843 keys; numeric disagreements in 0 groups.
  - Madrid: 1203 extra duplicate rows across 1011 keys; numeric disagreements in 0 groups.
  - Seville: 493 extra duplicate rows across 470 keys; numeric disagreements in 0 groups.
  - Valencia: 81 extra duplicate rows across 81 keys; numeric disagreements in 0 groups.
- Temperature is recorded in Kelvin (approximately 262–316 K).
- Pressure physical-range flags: 48; these are concentrated in Barcelona and require scale/error handling.

## Proposed cleaning decisions

1. Parse timestamps as offset-aware datetimes and use UTC as the join key; retain local Spain calendar fields for hour, weekday, season, and holidays.
2. Strip whitespace from city names, deduplicate by `(city, UTC timestamp)`, and aggregate numeric duplicates deterministically. Numeric duplicate values agree in this file.
3. Convert temperature from Kelvin to Celsius. Normalize pressure only when a value can be mapped to a plausible 800–1100 hPa scale; otherwise mark it missing and avoid using it as a required feature.
4. Drop columns that are entirely missing. Keep missing actual load as missing target rows rather than imputing labels; exclude those rows from supervised training/evaluation.
5. For generation/weather missingness, report counts and use only transformations justified by the modeling table. No future actual weather will be used for next-day features.
