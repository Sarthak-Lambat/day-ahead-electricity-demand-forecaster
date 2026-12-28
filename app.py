"""Streamlit presentation app for the frozen 2018 test-set forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "phase6_test_predictions.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "phase6_test_metrics.json"
IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "phase6_feature_importance.csv"

METHOD_COLUMNS = {
    "LightGBM": "lightgbm_prediction_mw",
    "Ridge regression": "ridge_prediction_mw",
    "Weekly baseline": "same_hour_last_week_mw",
    "Grid operator forecast": "operator_forecast_mw",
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
    frame["error_lightgbm_mw"] = frame["lightgbm_prediction_mw"] - frame["actual_load_mw"]
    return frame


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_importance() -> pd.DataFrame:
    return pd.read_csv(IMPORTANCE_PATH).head(15)


def metric_values(frame: pd.DataFrame, prediction_column: str) -> tuple[float, float, float]:
    actual = frame["actual_load_mw"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    error = predicted - actual
    return (
        float(np.mean(np.abs(error))),
        float(np.sqrt(np.mean(error**2))),
        float(100 * np.mean(np.abs(error) / np.abs(actual))),
    )


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        st.error("Phase 6 predictions are missing. Run the evaluation command first.")
        st.stop()

    predictions = load_predictions()
    metrics = load_metrics()
    importance = load_importance()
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
        st.divider()
        st.subheader("What is being compared?")
        st.write(
            "LightGBM and Ridge use the project's leakage-safe features. "
            "The weekly baseline uses actual demand from the same Spain-local hour seven days earlier."
        )
        st.caption("The grid operator forecast is included as a reference; its issue time is not documented.")

    selected = predictions[predictions["local_date"] == selected_date].copy()
    selected = selected.sort_values("local_hour")
    if selected.empty:
        st.warning("No predictions are available for this date.")
        st.stop()

    lightgbm_mae, lightgbm_rmse, lightgbm_mape = metric_values(selected, METHOD_COLUMNS["LightGBM"])
    peak_actual = float(selected.loc[selected["actual_load_mw"].idxmax(), "actual_load_mw"])
    peak_hour = int(selected.loc[selected["actual_load_mw"].idxmax(), "local_hour"])
    cards = st.columns(4)
    cards[0].metric("LightGBM MAE", f"{lightgbm_mae:,.0f} MW")
    cards[1].metric("LightGBM RMSE", f"{lightgbm_rmse:,.0f} MW")
    cards[2].metric("LightGBM MAPE", f"{lightgbm_mape:.2f}%")
    cards[3].metric("Actual peak", f"{peak_actual:,.0f} MW", f"hour {peak_hour:02d}:00")

    st.subheader(f"Hourly demand — {selected_date:%A, %d %B %Y}")
    chart = selected.set_index("local_hour")[["actual_load_mw", *METHOD_COLUMNS.values()]].rename(
        columns={
            "actual_load_mw": "Actual demand",
            "lightgbm_prediction_mw": "LightGBM",
            "ridge_prediction_mw": "Ridge regression",
            "same_hour_last_week_mw": "Weekly baseline",
            "operator_forecast_mw": "Grid operator forecast",
        }
    )
    chart.index.name = "Spain local hour"
    st.line_chart(chart, height=420)

    st.subheader("Hourly forecast table")
    table = selected[["local_hour", "actual_load_mw", *METHOD_COLUMNS.values()]].rename(
        columns={
            "local_hour": "Hour",
            "actual_load_mw": "Actual (MW)",
            "lightgbm_prediction_mw": "LightGBM (MW)",
            "ridge_prediction_mw": "Ridge (MW)",
            "same_hour_last_week_mw": "Weekly baseline (MW)",
            "operator_forecast_mw": "Operator forecast (MW)",
        }
    )
    table["LightGBM error (MW)"] = table["LightGBM (MW)"] - table["Actual (MW)"]
    st.dataframe(
        table.style.format({column: "{:,.0f}" for column in table.columns if column != "Hour"}),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Portfolio-level test results and feature importance"):
        overall = metrics["test_metrics"]
        overall_frame = pd.DataFrame(
            [
                {
                    "Method": method,
                    "MAE (MW)": values["mae_mw"],
                    "RMSE (MW)": values["rmse_mw"],
                    "MAPE": values["mape_pct"],
                }
                for method, values in overall.items()
            ]
        )
        st.dataframe(
            overall_frame.style.format({"MAE (MW)": "{:,.2f}", "RMSE (MW)": "{:,.2f}", "MAPE": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("The operator forecast is a benchmark, not a confirmed 12:00-cutoff forecast.")
        st.write("Top LightGBM importance values")
        importance_chart = importance.set_index("feature").sort_values("lightgbm_gain_proxy")
        st.bar_chart(importance_chart, height=360)

    st.caption(
        "Data source: cleaned SQLite pipeline and frozen Phase 6 predictions. "
        "All timestamps shown in this interface are Spain local wall-clock hours."
    )


if __name__ == "__main__":
    main()
