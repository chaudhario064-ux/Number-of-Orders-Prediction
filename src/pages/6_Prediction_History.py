import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from prediction_history import (
    load_prediction_history,
    clear_prediction_history
)
st.set_page_config(
    page_title="Prediction History",
    page_icon="📜",
    layout="wide"
)
st.title("Prediction History")
st.caption(
    "View, analyze and download all automatically saved order predictions."
)
st.divider()
# Load latest history records
try:
    history_data = load_prediction_history()
except Exception as error:
    st.error(f"Unable to load prediction history: {error}")
    st.stop()
if history_data.empty:
    st.info(
        "No prediction history available yet. "
        "Generate a Daily, Forecast or Batch prediction first."
    )
else:
    history_data["TargetDate"] = pd.to_datetime(
        history_data["TargetDate"],
        errors="coerce"
    )
    history_data["PredictionDate"] = pd.to_datetime(
        history_data["PredictionDate"],
        errors="coerce"
    )
    history_data["PredictedOrders"] = pd.to_numeric(
        history_data["PredictedOrders"],
        errors="coerce"
    )
    history_data = history_data.dropna(
        subset=["TargetDate", "PredictedOrders"]
    )
    # Filters
    st.subheader("Filter Prediction Records")
    col1, col2 = st.columns(2)
    prediction_types = sorted(
        history_data["PredictionType"].dropna().unique().tolist()
    )
    with col1:
        selected_types = st.multiselect(
            "Prediction Type",
            options=prediction_types,
            default=prediction_types
        )
    with col2:
        search_date = st.date_input(
            "Filter From Date",
            value=history_data["TargetDate"].min().date()
        )
    filtered_data = history_data[
        history_data["PredictionType"].isin(selected_types)
        & (
            history_data["TargetDate"].dt.date >= search_date
        )
    ].copy()
    st.divider()
    if filtered_data.empty:
        st.warning("No records found for the selected filters.")
    else:
        # KPI metrics
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Total Predictions",
            f"{len(filtered_data):,}"
        )
        col2.metric(
            "Total Predicted Orders",
            f"{filtered_data['PredictedOrders'].sum():,.0f}"
        )
        col3.metric(
            "Average Predicted Orders",
            f"{filtered_data['PredictedOrders'].mean():.2f}"
        )
        st.divider()
        # Prediction chart
        st.subheader("Prediction Trend")
        chart_data = (
            filtered_data
            .sort_values("TargetDate")
            .groupby("TargetDate", as_index=False)["PredictedOrders"]
            .mean()
        )
        fig = px.line(
            chart_data,
            x="TargetDate",
            y="PredictedOrders",
            markers=True,
            title="Predicted Orders Over Time"
        )
        fig.update_layout(
            template="plotly_white",
            xaxis_title="Prediction Target Date",
            yaxis_title="Predicted Orders"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
        st.divider()
        # History table
        st.subheader("All Prediction Records")
        display_data = filtered_data.sort_values(
            "TargetDate",
            ascending=False
        ).copy()
        display_data["TargetDate"] = (
            display_data["TargetDate"].dt.strftime("%Y-%m-%d")
        )
        display_data["PredictionDate"] = (
            display_data["PredictionDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )
        # CSV download
        csv_data = filtered_data.to_csv(
            index=False
        ).encode("utf-8")
        st.download_button(
            label="Download Prediction History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )
st.divider()
# Clear history
st.subheader("Manage Prediction History")
confirm_delete = st.checkbox(
    "I confirm that I want to delete all prediction history records."
)
if st.button(
    "Clear All Prediction History",
    type="secondary",
    disabled=not confirm_delete
):
    try:
        clear_prediction_history()
        st.success("Prediction history cleared successfully.")
        st.rerun()
    except Exception as error:
        st.error(f"Unable to clear history: {error}")
st.divider()
st.caption(
    "Number of Orders Prediction | Prediction History Module"
)
