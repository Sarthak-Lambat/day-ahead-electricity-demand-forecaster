# Phase 2 — SQLite cleaning pipeline

The raw CSVs remain unchanged. `data/processed/spain_demand.sqlite` contains the raw payloads, cleaned city-hour weather, and a one-row-per-energy-hour modeling table.

## Decisions

- Parsed source timestamps as offset-aware datetimes, joined on UTC, and derived Spain calendar fields in `Europe/Madrid`.
- Stripped the leading space from Barcelona and deduplicated weather by `(city, UTC hour)`; duplicate numeric measurements were combined by their mean.
- Converted temperatures from Kelvin to Celsius. Pressure was retained in hPa only when a power-of-ten normalization produced a plausible 800–1100 hPa value; otherwise it is null.
- Used an equal-weight mean across the five cities because the source provides no population or grid-zone weights. This is transparent and reproducible, but it is a proxy rather than a claim about national load allocation.
- Same-hour observed weather is stored for audit and exploration only. Forecast features must use only weather timestamps at or before the local 12:00 issue cutoff; the cutoff test is in `tests/test_time_rules.py`.

## Output facts

- Energy rows: 35,064.
- Raw weather rows: 178,396; cleaned city-hour rows: 175,320.
- Duplicate weather rows removed: 3,076.
- Cities: 5; modeling rows with all five cities: 35,064 / 35,064.
- Missing actual-load rows retained for audit: 36.
- Clean pressure values left null: 6.
