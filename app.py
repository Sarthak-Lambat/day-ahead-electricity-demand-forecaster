"""Interview-friendly Streamlit explorer for the frozen 2018 forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "reports"
PREDICTIONS_PATH = REPORTS / "phase6_test_predictions.csv"
METRICS_PATH = REPORTS / "phase6_test_metrics.json"
IMPORTANCE_PATH = REPORTS / "phase6_feature_importance.csv"
BREAKDOWN_PATH = REPORTS / "phase6_error_breakdown.csv"
AUDIT_PATH = REPORTS / "audit.json"

METHOD_COLUMNS = {
    "LightGBM": "lightgbm_prediction_mw",
    "Ridge regression": "ridge_prediction_mw",
    "Weekly baseline": "same_hour_last_week_mw",
    "Grid operator forecast": "operator_forecast_mw",
}
METHOD_KEYS = {
    "LightGBM": "lightgbm",
    "Ridge regression": "ridge",
    "Weekly baseline": "same_hour_last_week",
    "Grid operator forecast": "operator",
}


st.set_page_config(
    page_title="Spain Electricity Demand Forecaster",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data
def load_predictions() -> pd.DataFrame:
    frame = pd.read_csv(PREDICTIONS_PATH)
    frame["local_date"] = pd.to_datetime(frame["local_date"]).dt.date
    frame["is_dst"] = frame["timestamp_local"].str.endswith("+02:00")
    return frame


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_importance() -> pd.DataFrame:
    return pd.read_csv(IMPORTANCE_PATH).head(15)


@st.cache_data
def load_breakdown() -> pd.DataFrame:
    return pd.read_csv(BREAKDOWN_PATH)


@st.cache_data
def load_audit() -> dict:
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def metric_values(frame: pd.DataFrame, prediction_column: str) -> tuple[float, float, float, float]:
    actual = frame["actual_load_mw"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    error = predicted - actual
    return (
        float(np.mean(np.abs(error))),
        float(np.sqrt(np.mean(error**2))),
        float(100 * np.mean(np.abs(error) / np.abs(actual))),
        float(np.mean(error)),
    )


def metrics_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for label, key in METHOD_KEYS.items():
        values = metrics["test_metrics"][key]
        rows.append(
            {
                "Method": label,
                "MAE (MW)": values["mae_mw"],
                "RMSE (MW)": values["rmse_mw"],
                "MAPE": values["mape_pct"],
                "Coverage": values.get("coverage_pct", 100.0),
            }
        )
    return pd.DataFrame(rows)


def format_number(value: float) -> str:
    return f"{value:,.0f} MW"


def render_forecast_tab(selected: pd.DataFrame, shown_methods: list[str], selected_date) -> None:
    chart_columns = ["actual_load_mw"] + [METHOD_COLUMNS[label] for label in shown_methods]
    chart = selected.set_index("local_hour")[chart_columns].rename(
        columns={
            "actual_load_mw": "Actual demand",
            "lightgbm_prediction_mw": "LightGBM",
            "ridge_prediction_mw": "Ridge regression",
            "same_hour_last_week_mw": "Weekly baseline",
            "operator_forecast_mw": "Grid operator forecast",
        }
    )
    chart.index.name = "Spain local hour"
    st.line_chart(chart, height=430)

    st.info(
        "Read the chart from left to right as Spain local wall-clock time. "
        "The model forecast is made at the previous day's 12:00 cutoff; actual demand is shown only because this is a historical test date."
    )

    st.subheader("Hourly forecast table")
    table_columns = ["local_hour", "actual_load_mw"] + [METHOD_COLUMNS[label] for label in shown_methods]
    table = selected[table_columns].rename(
        columns={
            "local_hour": "Hour",
            "actual_load_mw": "Actual (MW)",
            "lightgbm_prediction_mw": "LightGBM (MW)",
            "ridge_prediction_mw": "Ridge (MW)",
            "same_hour_last_week_mw": "Weekly baseline (MW)",
            "operator_forecast_mw": "Operator forecast (MW)",
        }
    )
    if "LightGBM (MW)" in table.columns:
        table["LightGBM error (MW)"] = table["LightGBM (MW)"] - table["Actual (MW)"]
    st.dataframe(
        table.style.format({column: "{:,.0f}" for column in table.columns if column != "Hour"}),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download this day's predictions",
        data=selected.to_csv(index=False).encode("utf-8"),
        file_name=f"spain_demand_{selected_date.isoformat()}.csv",
        mime="text/csv",
    )


def render_diagnostics_tab(selected: pd.DataFrame, selected_method: str, selected_date) -> None:
    prediction_column = METHOD_COLUMNS[selected_method]
    mae, rmse, mape, bias = metric_values(selected, prediction_column)
    selected = selected.copy()
    selected["error_mw"] = selected[prediction_column] - selected["actual_load_mw"]
    selected["absolute_error_mw"] = selected["error_mw"].abs()

    st.subheader(f"Why did {selected_method} perform this way on {selected_date:%d %B %Y}?")
    cards = st.columns(4)
    cards[0].metric("MAE", format_number(mae))
    cards[1].metric("RMSE", format_number(rmse))
    cards[2].metric("MAPE", f"{mape:.2f}%")
    cards[3].metric("Average bias", f"{bias:+,.0f} MW", "positive = over-forecast")

    error_chart = selected.set_index("local_hour")[["error_mw"]].rename(columns={"error_mw": "Forecast error (MW)"})
    error_chart.index.name = "Spain local hour"
    st.bar_chart(error_chart, height=330)
    st.caption("Positive bars mean the forecast was above actual demand; negative bars mean it was below actual demand.")

    largest = selected.nlargest(3, "absolute_error_mw")[["local_hour", "actual_load_mw", prediction_column, "error_mw"]]
    largest = largest.rename(
        columns={
            "local_hour": "Hour",
            "actual_load_mw": "Actual (MW)",
            prediction_column: "Forecast (MW)",
            "error_mw": "Error (MW)",
        }
    )
    st.write("Largest misses on this date")
    st.dataframe(largest.style.format("{:,.0f}"), use_container_width=True, hide_index=True)


def render_test_context(metrics: dict, importance: pd.DataFrame, breakdown: pd.DataFrame, selected_method: str) -> None:
    st.subheader("Locked 2018 test-set comparison")
    st.caption("These metrics are from the full 2018 holdout, not just the selected date.")
    overall = metrics_table(metrics)
    st.dataframe(
        overall.style.format(
            {"MAE (MW)": "{:,.2f}", "RMSE (MW)": "{:,.2f}", "MAPE": "{:.2f}%", "Coverage": "{:.2f}%"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    method_key = METHOD_KEYS[selected_method]
    method_breakdown = breakdown[breakdown["method"] == method_key].copy()
    st.subheader(f"{selected_method} error by hour, month, and holiday status")
    if method_breakdown.empty:
        st.info("Detailed grouped errors are available for the learned models. Baseline results are shown in the full test-set table above.")
        return
    dimension = st.selectbox("Breakdown", ["hour", "month", "holiday"], format_func=str.title)
    view = method_breakdown[method_breakdown["dimension"] == dimension].copy()
    if dimension in {"hour", "month"}:
        view["group"] = view["group"].astype(str).str.zfill(2)
    view = view.set_index("group")[["mae_mw", "rmse_mw", "mape_pct"]].rename(
        columns={"mae_mw": "MAE (MW)", "rmse_mw": "RMSE (MW)", "mape_pct": "MAPE (%)"}
    )
    st.bar_chart(view[["MAE (MW)"]], height=300)
    st.dataframe(view.style.format("{:,.2f}"), use_container_width=True)

    st.subheader("What the model used most")
    st.caption("LightGBM split importance is a ranking signal, not a causal effect size.")
    importance_chart = importance.set_index("feature").sort_values("lightgbm_gain_proxy")
    st.bar_chart(importance_chart, height=360)
    st.dataframe(importance, use_container_width=True, hide_index=True)


def render_method_tab() -> None:
    st.subheader("Forecast protocol")
    st.write(
        "For a target date D, the forecast is issued at 12:00 local Spain time on D−1. "
        "The dashboard displays predictions that were already generated during the locked Phase 6 evaluation; it does not retrain or use the actual demand of the selected date to create a forecast."
    )
    workflow = st.columns(4)
    workflow[0].metric("Issue time", "12:00", "Europe/Madrid")
    workflow[1].metric("Target", "Next local day", "Hourly demand")
    workflow[2].metric("Train / validate", "2015–16 / 2017", "Chronological")
    workflow[3].metric("Final holdout", "2018", "Used once")

    st.subheader("Feature groups")
    st.markdown(
        """
        - **Demand history:** cutoff demand, recent lags, and the same local hour one week earlier.
        - **Weather:** temperature, humidity, wind, and pressure observed at the cutoff and 24 hours before it.
        - **Temperature response:** heating degree, cooling degree, and squared cooling degree features around an 18°C reference.
        - **Calendar:** reference-coded hour, weekday, and month, Spanish holidays, daylight-saving flag, and annual cyclic terms.
        """
    )
    st.subheader("Why the comparisons matter")
    st.write(
        "Ridge is a transparent linear benchmark. LightGBM can represent nonlinear temperature effects and interactions. "
        "The weekly baseline tests whether a model adds value beyond a simple seasonal rule. The operator forecast is shown for context, but its issue time is undocumented."
    )


def render_glossary_tab() -> None:
    st.subheader("Project glossary")
    st.write(
        "Use this page to explain the dashboard in an interview. Each entry defines the term, shows how it is calculated here, and explains why it matters for a day-ahead electricity forecast."
    )

    st.markdown("### Forecasting and time")
    with st.expander("Day-ahead forecast / target", expanded=True):
        st.markdown(
            "**Meaning:** A forecast made one local day before the demand occurs. The **target** is Spain's actual total load for each target hour, measured in MW.\n\n"
            "**In this project:** A target date D contains the 24 next-day hourly demand values that the system is trying to predict. The app displays those historical actuals only for evaluation; they would not be available when the real forecast is issued."
        )
    with st.expander("Issue time and cutoff"):
        st.markdown(
            "**Meaning:** The issue time is when a forecast becomes available. The **cutoff** is the latest timestamp a feature may use.\n\n"
            "**Calculation here:** For every target hour on date D, `forecast_cutoff = D−1 at 12:00 Europe/Madrid`. The feature test rejects any source timestamp after that cutoff.\n\n"
            "**Why it matters:** Without a cutoff, a model can accidentally use information that would not exist at forecast time and produce an unrealistically good score."
        )
    with st.expander("Local time, UTC, and daylight saving time (DST)"):
        st.markdown(
            "**Meaning:** UTC is a stable global clock; Europe/Madrid local time is the clock used by Spanish operations. DST changes the local UTC offset.\n\n"
            "**Calculation here:** Source timestamps are joined in UTC, while hour, weekday, holidays, cutoffs, and the weekly baseline are calculated in `Europe/Madrid`. On DST transition days, the same local hour is not assumed to be exactly 168 UTC hours away.\n\n"
            "**Why it matters:** A fixed UTC subtraction can select the wrong wall-clock hour around the spring and autumn clock changes."
        )
    with st.expander("Chronological split, validation, and holdout test"):
        st.markdown(
            "**Meaning:** The train set fits the model, validation helps choose the model, and the holdout test estimates final performance.\n\n"
            "**Calculation here:** Train = 2015–2016, validation = 2017, test = 2018. No random split is used because future observations should not teach a model about the past. The 2018 test set is read only for the final evaluation."
        )

    st.markdown("### Metrics and comparisons")
    with st.expander("MAE — mean absolute error", expanded=True):
        st.markdown(
            "**Formula:** `MAE = mean(|forecast − actual|)`\n\n"
            "**Units:** MW.\n\n"
            "**In this project:** It is the average size of the forecast miss, ignoring whether the model was too high or too low. It is easy to explain to a grid-planning audience and is the primary intuitive accuracy measure."
        )
    with st.expander("RMSE — root mean squared error"):
        st.markdown(
            "**Formula:** `RMSE = sqrt(mean((forecast − actual)²))`\n\n"
            "**Units:** MW.\n\n"
            "**In this project:** Squaring makes large misses count more heavily than MAE. Comparing RMSE with MAE helps reveal whether a model occasionally makes especially large errors."
        )
    with st.expander("MAPE — mean absolute percentage error"):
        st.markdown(
            "**Formula:** `MAPE = 100 × mean(|forecast − actual| / |actual|)`\n\n"
            "**Units:** percent.\n\n"
            "**In this project:** It expresses the typical miss relative to demand size, which makes comparisons easier across hours. Demand is always positive here, but MAPE can be unstable for targets close to zero."
        )
    with st.expander("Bias / signed error"):
        st.markdown(
            "**Formula:** `bias = mean(forecast − actual)`\n\n"
            "**Interpretation:** Positive bias means systematic over-forecasting; negative bias means under-forecasting. Unlike MAE, positive and negative errors can cancel.\n\n"
            "**In this project:** The Day diagnostics tab shows bias for the selected date so an interviewer can distinguish a consistently high forecast from a forecast with balanced random errors."
        )
    with st.expander("Peak demand and coverage"):
        st.markdown(
            "**Peak demand:** The largest actual hourly load on the selected date. The app reports its local hour because a model can have a reasonable average error yet miss the daily peak.\n\n"
            "**Coverage:** The percentage of eligible rows for which a method produced a prediction. The learned models have 100% coverage on the evaluated feature rows; baseline coverage is reported separately because a historical source can be missing."
        )
    with st.expander("Baseline and operator forecast"):
        st.markdown(
            "**Baseline:** A simple comparison rule that answers, 'Does the model improve on a reasonable shortcut?'\n\n"
            "**Weekly baseline here:** Uses actual demand from the same Spain-local hour seven local calendar days earlier.\n\n"
            "**Operator forecast here:** The dataset's supplied `total load forecast`. It is useful context, but its issue timestamp is not documented, so it is not treated as a confirmed 12:00-cutoff competitor."
        )

    st.markdown("### Features and model terms")
    with st.expander("Feature, lag, and leakage"):
        st.markdown(
            "**Feature:** An input variable used to make a prediction. A **lag** is a value from an earlier time, such as demand 24 hours before the cutoff.\n\n"
            "**Leakage:** Information from after the issue cutoff, or information derived from the target being predicted, accidentally entering a feature.\n\n"
            "**In this project:** Every demand and weather source timestamp is recorded and checked against the cutoff. This is why a feature can be both predictive and admissible."
        )
    with st.expander("Weather lags and five-city aggregation"):
        st.markdown(
            "Weather features are the equal-weight mean of Madrid, Barcelona, Valencia, Seville, and Bilbao after cleaning. The model uses weather at the cutoff and 24 hours earlier, not weather observed during the target hours.\n\n"
            "Equal weighting is used because the source provides no population, demand-zone, or grid-weight metadata. It is transparent and reproducible, but it is a proxy for national conditions."
        )
    with st.expander("Heating degree, cooling degree, and temperature response"):
        st.markdown(
            "Using an 18°C reference temperature: `heating_degree = max(18 − temperature, 0)` and `cooling_degree = max(temperature − 18, 0)`. The model also receives `cooling_degree²`.\n\n"
            "**Why:** Electricity demand can increase in both cold and hot conditions because of heating and air conditioning. These piecewise features represent that U-shaped relationship more clearly than one raw temperature coefficient."
        )
    with st.expander("Calendar features, holiday, and reference coding"):
        st.markdown(
            "Calendar features represent recurring demand patterns: local hour, weekday, month, Spanish holiday flag, DST flag, and cyclic day-of-year terms.\n\n"
            "Reference coding omits one category from each one-hot family so a linear model does not receive redundant columns. For example, weekday indicators compare the other weekdays with one reference weekday."
        )
    with st.expander("Ridge regression and regularization"):
        st.markdown(
            "**Meaning:** Ridge is a linear regression model with a penalty on large coefficients. Its objective adds `alpha × sum(coefficient²)` to the squared-error loss.\n\n"
            "**In this project:** Demand lags are correlated with one another, so a small `alpha = 1.0` stabilizes the coefficients while keeping the model linear and explainable. Standardization puts MW features and 0/1 calendar indicators on comparable scales."
        )
    with st.expander("LightGBM"):
        st.markdown(
            "**Meaning:** LightGBM is a gradient-boosted decision-tree model. It builds many small trees sequentially, with each tree correcting errors left by earlier trees.\n\n"
            "**In this project:** It can learn nonlinear temperature effects and interactions such as 'weekday × hour' without manually specifying every interaction. Its 2017 validation result selected it over Ridge; the test result was then reported once."
        )
    with st.expander("Feature importance"):
        st.markdown(
            "The importance chart uses LightGBM split importance: how often a feature was selected to split a tree, aggregated across the model.\n\n"
            "**In this project:** The weekly demand lag and annual seasonality terms rank highly, which is consistent with electricity demand having strong persistence and seasonal structure. Importance is a ranking signal, not a causal effect and not a signed coefficient."
        )

    st.markdown("### Data and deployment terms")
    with st.expander("Audit, duplicate, missing target, and impossible sensor value"):
        st.markdown(
            "**Audit:** A read-only inspection of schema, timestamps, duplicates, missingness, ranges, and physical plausibility before modeling.\n\n"
            "**Duplicate:** Multiple weather records for the same city and UTC timestamp. The pipeline deduplicates them deterministically before aggregation.\n\n"
            "**Missing target:** An hour without actual load. It is retained for audit but excluded from supervised training and evaluation; labels are not imputed.\n\n"
            "**Impossible sensor value:** A value outside a physically plausible range, such as negative wind speed or humidity outside 0–100%. The cleaning pipeline flags and converts invalid measurements to missing rather than silently trusting them."
        )
    with st.expander("SQLite modeling table"):
        st.markdown(
            "SQLite is a file-based relational database. Here it stores the raw payloads, cleaned city-hour weather, and one modeling row per energy timestamp. It makes joins, audit queries, and reproducible feature construction easier than repeatedly parsing two CSV files."
        )
    with st.expander("Frozen predictions and deployment"):
        st.markdown(
            "**Frozen predictions:** Phase 6 model outputs saved to `reports/phase6_test_predictions.csv`. The app reads those artifacts instead of retraining, so the public dashboard matches the reported evaluation.\n\n"
            "**Deployment:** Streamlit Community Cloud checks out the GitHub repository, installs `requirements.txt`, and runs `app.py`. Pushing a new commit to `main` triggers a rebuild; raw CSVs are not required by the dashboard because the Phase 6 artifacts are committed."
        )


def main() -> None:
    required = [PREDICTIONS_PATH, METRICS_PATH, IMPORTANCE_PATH, BREAKDOWN_PATH]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error(f"Missing Phase 6 artifacts: {', '.join(missing)}. Run `python -m src.evaluation` first.")
        st.stop()

    predictions = load_predictions()
    metrics = load_metrics()
    importance = load_importance()
    breakdown = load_breakdown()
    audit = load_audit() if AUDIT_PATH.exists() else None
    dates = sorted(predictions["local_date"].unique())

    st.title("⚡ Spain day-ahead electricity demand forecaster")
    st.caption(
        "Frozen 2018 holdout predictions • Forecast issued at 12:00 Europe/Madrid • "
        "No model retraining occurs in this app"
    )

    with st.sidebar:
        st.header("Explore a test date")
        selected_date = st.selectbox(
            "Target date",
            dates,
            index=0,
            format_func=lambda value: value.strftime("%A, %d %B %Y"),
        )
        shown_methods = st.multiselect(
            "Forecast lines to show",
            list(METHOD_COLUMNS),
            default=["LightGBM", "Ridge regression", "Weekly baseline", "Grid operator forecast"],
        )
        selected_method = st.selectbox("Detailed error analysis", list(METHOD_COLUMNS), index=0)
        st.divider()
        st.subheader("What is being compared?")
        st.write(
            "LightGBM and Ridge use leakage-safe features. The weekly baseline uses actual demand from the same Spain-local hour seven days earlier."
        )
        st.caption("The grid operator forecast is included as a reference; its issue time is not documented.")

    selected = predictions[predictions["local_date"] == selected_date].copy().sort_values("local_hour")
    if selected.empty:
        st.warning("No predictions are available for this date.")
        st.stop()
    if not shown_methods:
        st.warning("Select at least one forecast line in the sidebar.")
        st.stop()

    lightgbm_mae, lightgbm_rmse, lightgbm_mape, _ = metric_values(selected, METHOD_COLUMNS["LightGBM"])
    peak_actual = float(selected.loc[selected["actual_load_mw"].idxmax(), "actual_load_mw"])
    peak_hour = int(selected.loc[selected["actual_load_mw"].idxmax(), "local_hour"])
    day_type = "Spanish holiday" if int(selected["is_holiday"].max()) else "Non-holiday"
    time_type = "DST is active" if bool(selected["is_dst"].any()) else "Standard time"

    st.info(
        f"**Selected date:** {selected_date:%A, %d %B %Y} • **Day type:** {day_type} • **Clock:** {time_type}. "
        "Choose a date to see the hourly forecast profile, then use the diagnostics and method tabs to explain performance."
    )
    cards = st.columns(4)
    cards[0].metric("LightGBM MAE", format_number(lightgbm_mae))
    cards[1].metric("LightGBM RMSE", format_number(lightgbm_rmse))
    cards[2].metric("LightGBM MAPE", f"{lightgbm_mape:.2f}%")
    cards[3].metric("Actual peak", format_number(peak_actual), f"hour {peak_hour:02d}:00")

    forecast_tab, diagnostics_tab, test_tab, method_tab, glossary_tab = st.tabs(
        ["Forecast explorer", "Day diagnostics", "Test-set context", "How it works", "Glossary"]
    )
    with forecast_tab:
        render_forecast_tab(selected, shown_methods, selected_date)
    with diagnostics_tab:
        render_diagnostics_tab(selected, selected_method, selected_date)
    with test_tab:
        render_test_context(metrics, importance, breakdown, selected_method)
    with method_tab:
        render_method_tab()
    with glossary_tab:
        render_glossary_tab()

    with st.expander("Data audit facts"):
        if audit:
            energy = audit["energy"]
            weather = audit["weather"]
            audit_frame = pd.DataFrame(
                [
                    {"Fact": "Energy rows", "Value": f"{energy['rows']:,}"},
                    {"Fact": "Raw weather rows", "Value": f"{weather['rows']:,}"},
                    {"Fact": "Missing actual-load rows", "Value": f"{len(energy['target_missing_timestamps']):,}"},
                    {"Fact": "Weather cities", "Value": f"{len(weather['city_summaries'])}"},
                    {"Fact": "Weather duplicate extra rows", "Value": f"{sum(item['duplicate_extra_rows'] for item in weather['city_summaries'].values()):,}"},
                ]
            )
            st.dataframe(audit_frame, use_container_width=True, hide_index=True)
            st.write("These facts describe the raw input. Cleaning decisions are documented in `reports/audit.md` and the project README.")

    st.caption(
        "Data source: cleaned SQLite pipeline and frozen Phase 6 predictions. "
        "All timestamps shown in this interface are Spain local wall-clock hours."
    )


if __name__ == "__main__":
    main()
