# Spain Day-Ahead Electricity Demand Forecaster

An end-to-end data science project forecasting Spain's total hourly electricity demand for the next local day. Forecasts are issued at **12:00 Europe/Madrid** for all 24 hours of the following local calendar day.

The project is designed to be explainable in an interview: every split is chronological, every feature has an explicit availability time, and the final 2018 test set is kept separate from model selection.

## Results

The final evaluation uses 2018 as a locked holdout. Models were trained on 2015–2016; 2017 was used for validation and model selection.

| Method | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| LightGBM | 1,848.77 | 2,576.69 | 6.36% |
| Ridge linear regression | 2,057.86 | 2,735.79 | 7.11% |
| Same local hour one week earlier | 2,632.25 | 3,803.88 | 9.08% |
| Grid operator forecast | 269.82 | 389.33 | 0.93% |

LightGBM improves on the admissible weekly baseline. The operator forecast is much stronger, but its issue timestamp is not included in the source data, so it is a reference benchmark rather than a confirmed 12:00-cutoff comparison.

The interactive app shows the hourly forecast against actual demand for any 2018 test date.

## Data

The source files come from [Energy Consumption, Generation, Prices and Weather](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather):

- `energy_dataset.csv`: hourly demand, generation, prices, and the supplied operator forecast.
- `weather_features.csv`: hourly weather observations for five Spanish cities.

Raw data is intentionally excluded from Git. Add both CSVs to `data/raw/` before running the pipeline.

The audit found 35,064 energy rows, 178,396 raw weather rows, duplicate city/timestamp weather records, 36 missing actual-load values, temperatures stored in Kelvin, and pressure values requiring scale validation. The raw files are never modified.

## Method

### Cleaning and database

- Parse offset-aware timestamps and use UTC as the join key.
- Derive Spain-local hour, weekday, month, season, and holiday fields using `Europe/Madrid`.
- Strip city-name whitespace and deduplicate weather by `(city, UTC timestamp)`.
- Convert temperature from Kelvin to Celsius.
- Normalize pressure only when the result is plausible hPa; otherwise leave it missing.
- Combine the five cities with an equal-weight mean because the source provides no population, demand-zone, or grid-weight metadata. This is transparent, but it is only a national-weather proxy.
- Store raw payloads, cleaned city-hour weather, and the one-row-per-energy-hour modeling table in SQLite.

### Forecast-safe features

For a target hour on local date `D`, the issue cutoff is `D - 1 day at 12:00 Europe/Madrid`.

- Demand lags: demand at the cutoff, 1/24/48/168 hours before the cutoff, and the same local wall-clock hour seven local days earlier.
- Weather: temperature, humidity, wind speed, and pressure at the cutoff and 24 hours earlier.
- Heating degree, cooling degree, and squared cooling degree features using an 18°C reference.
- Reference-coded hour, weekday, and month indicators, holiday flag, DST flag, and cyclic day-of-year terms.

Every source timestamp is checked against the local-noon cutoff. The DST-aware weekly baseline uses the same Spain wall-clock hour seven local calendar days earlier rather than subtracting a fixed 168 UTC hours.

### Models and evaluation

- Ridge regression provides a stable, interpretable linear benchmark for correlated demand lags.
- LightGBM captures nonlinear relationships and interactions without requiring manual interaction terms.
- Random seed: `42`.
- Splits: train `2015–2016`, validation `2017`, test `2018`.
- Metrics: MAE, RMSE, and MAPE.
- Error reports: by local hour, month, and holiday status.

## Project layout

```text
app.py                         Streamlit test-date explorer
src/audit.py                   Raw-data audit
src/clean.py                   SQLite cleaning pipeline
src/time_rules.py              Spain cutoff and DST rules
src/baselines.py               Weekly and operator baselines
src/features.py                Leakage-safe feature construction
src/models.py                  Ridge and LightGBM training
src/evaluation.py              Final 2018 holdout evaluation
notebooks/phase3_exploration.py  Exploration calculations and charts
tests/                         Unit and leakage-safety tests
reports/                       Reproducible audit and evaluation outputs
data/raw/                      Local CSVs; ignored by Git
data/processed/                Local SQLite database; ignored by Git
```

## Run from a fresh clone

```bash
git clone https://github.com/Sarthak-Lambat/day-ahead-electricity-demand-forecaster.git
cd day-ahead-electricity-demand-forecaster

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place these files in `data/raw/`:

```text
data/raw/energy_dataset.csv
data/raw/weather_features.csv
```

On macOS, configure the OpenMP runtime before running the model commands. With Homebrew:

```bash
brew install libomp
export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib:${DYLD_LIBRARY_PATH:-}"
```

Run the reproducible pipeline:

```bash
python -m src.audit
python -m src.clean
python notebooks/phase3_exploration.py
python -m src.baselines --split validation
python -m src.models
python -m src.evaluation
python -m unittest discover -s tests -v
```

Linux environments generally provide the required OpenMP runtime through their package manager.

Launch the app after Phase 6 has generated its prediction artifacts:

```bash
streamlit run app.py
```

### Using the deployed app

The deployed dashboard is a presentation layer over the committed Phase 6 artifacts. It does not retrain a model in the browser and it does not use actual demand from the selected date to create a forecast. This makes the demo reproducible: every visitor sees the same locked 2018 predictions used in the final evaluation.

1. **Choose a target date.** Use the sidebar selector to choose any available 2018 test date. The status banner identifies whether the day is a Spanish holiday and whether daylight-saving time is active.
2. **Choose comparison lines.** The sidebar can show or hide LightGBM, Ridge, the same-local-hour-last-week baseline, and the supplied operator forecast.
3. **Read the Forecast explorer tab.** The line chart uses Spain local wall-clock hours. Actual demand is visible because the selected date is historical; in a real forecast issued before the day begins, that actual line would not yet exist. The table shows each hourly prediction and the LightGBM error. Use **Download this day's predictions** to save the selected date as CSV.
4. **Use Day diagnostics to explain mistakes.** Select a method to see that day's MAE, RMSE, MAPE, average signed bias, error by hour, and three largest misses. Positive errors mean over-forecasting; negative errors mean under-forecasting.
5. **Use Test-set context to avoid over-interpreting one day.** This tab compares all methods on the full 2018 holdout and lets you inspect error by hour, month, or holiday status. It also displays the LightGBM importance ranking.
6. **Use How it works during an interview.** This tab explains the 12:00 Europe/Madrid cutoff, chronological split, feature groups, and why the baselines are included.
7. **Open the Glossary tab.** It defines terms such as MAE, RMSE, MAPE, bias, lag, leakage, DST, heating/cooling degree, Ridge, LightGBM, feature importance, baseline, coverage, and frozen predictions. Each entry explains both the calculation and its relevance to this project.
8. **Open Data audit facts for provenance.** The expandable section summarizes energy rows, weather rows, missing target rows, city count, and duplicate weather records found before cleaning.

### Deploying and updating the app

For Streamlit Community Cloud, create an app from the public GitHub repository with:

```text
Repository: Sarthak-Lambat/day-ahead-electricity-demand-forecaster
Branch: main
Main file: app.py
Python: 3.11
```

`requirements.txt` is in the repository root, and all files read by the dashboard under `reports/` are committed. The raw CSVs are intentionally not needed by the deployed dashboard. If you change the model or regenerate the Phase 6 artifacts, commit the updated code and reports and push to `main`; Streamlit Community Cloud will rebuild the app from that commit.

The app URL created for this project is:

<https://day-ahead-electricity-demand-forecaster-npwh5jigqkmujjwi9mat69.streamlit.app/>

## Tests and reproducibility

The test suite covers timestamp parsing, DST-aware cutoff behavior, rejection of future features, weather deduplication, pressure normalization, database row counts, and baseline source timing.

Run it with:

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

- The weather aggregation is equal-weighted because the source does not provide better spatial weights.
- The operator forecast's issue time is unknown, so its excellent score should not be interpreted as a fair comparison with this 12:00-cutoff model.
- Weather features are observed historical weather at or before the cutoff, not a separate weather forecast. A production system would need weather forecasts available at issue time.
- The project does not model price response, generation constraints, outages, or demand-side events.
- The supplied data contains missing target rows and a limited historical period. A production model would need monitoring, retraining rules, and a live data-quality contract.
- Next improvements would be a documented weather-forecast feed, holiday-specific effects, probabilistic prediction intervals, and rolling-origin backtesting.

## Interview prompts

- How did you prove that no feature uses information after the 12:00 issue cutoff?
- Why is the same local hour one week earlier safer across daylight-saving transitions than subtracting 168 UTC hours?
- Why did you use both a linear model and LightGBM?
- Why is the operator forecast not an apples-to-apples benchmark?
