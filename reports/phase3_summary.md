# Phase 3 — Exploration

This report uses `35,028` rows with non-missing actual demand and equal-weight five-city temperature.

## Results

- Mean demand is lowest at local hour **04:00** (22,709 MW) and highest at **13:00** (32,186 MW).
- The highest-mean weekday is **Wednesday** (29,742 MW); the lowest is **Sunday** (26,352 MW).
- The highest-mean season is **Winter** (29,304 MW); the lowest is **Spring** (27,968 MW).
- The raw Pearson correlation between same-hour temperature and demand is **0.205**. This is not used as a causal claim because calendar, season, and hour are confounded with temperature.
- Demand is noticeably higher in the warmest bins: the 30–35°C bin averages 32,736 MW, versus 27,980 MW in the 15–20°C bin. Sparse edge bins are interpreted cautiously.

## Modeling implications

- Hour and weekday should be explicit calendar features; the hourly profile is strongly non-flat.
- Temperature should not be represented only as a linear term. Heating and cooling degree features can express the U-shaped relationship while remaining interpretable.
- These plots describe the target and do not determine the train/validation/test split. The chronological split remains 2015–2016 / 2017 / 2018.

## Outputs

- `phase3_hour_profile.csv`
- `phase3_weekday_profile.csv`
- `phase3_season_profile.csv`
- `phase3_temperature_bins.csv`
- `phase3_exploration.svg`
