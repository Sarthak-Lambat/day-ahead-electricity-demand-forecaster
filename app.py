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

    forecast_tab, diagnostics_tab, test_tab, method_tab = st.tabs(
        ["Forecast explorer", "Day diagnostics", "Test-set context", "How it works"]
    )
    with forecast_tab:
        render_forecast_tab(selected, shown_methods, selected_date)
    with diagnostics_tab:
        render_diagnostics_tab(selected, selected_method, selected_date)
    with test_tab:
        render_test_context(metrics, importance, breakdown, selected_method)
    with method_tab:
        render_method_tab()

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
