import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from forecasting import forecast_orders, history
from prediction_history import save_prediction_records
st.set_page_config(
    page_title="Order Forecasting",
    page_icon="📈",
    layout="wide"
)
st.title("Daily & Weekly Order Forecasting")
st.caption(
    "Generate future customer order forecasts using Machine Learning."
)
st.divider()
latest_date = history["Date"].max().date()
st.info(f"Latest historical date: {latest_date}")
forecast_days = st.selectbox(
    "Select Forecast Period",
    options=[7, 14, 30],
    format_func=lambda x: f"{x} Days"
)
if st.button("Generate Forecast", type="primary"):
    try:
        with st.spinner("Generating forecast..."):
            forecast = forecast_orders(forecast_days)
        # Automatically save forecast records.
        saved_records = save_prediction_records(
            forecast,
            "Forecast"
        )
        st.success(
            f"Forecast generated successfully! "
            f"{saved_records} records saved to Prediction History."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Total Predicted Orders",
            f"{forecast['PredictedOrders'].sum():,.0f}"
        )
        col2.metric(
            "Average Daily Orders",
            f"{forecast['PredictedOrders'].mean():.2f}"
        )
        col3.metric(
            "Forecast Period",
            f"{forecast_days} Days"
        )
        st.divider()
        st.subheader("Forecast Visualization")
        fig = px.line(
            forecast,
            x="Date",
            y="PredictedOrders",
            markers=True,
            title=f"{forecast_days}-Day Order Forecast"
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Predicted Orders",
            template="plotly_white"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
        st.subheader("Forecast Data")
        st.dataframe(
            forecast,
            use_container_width=True,
            hide_index=True
        )
        csv_data = forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Forecast CSV",
            data=csv_data,
            file_name=f"order_forecast_{forecast_days}_days.csv",
            mime="text/csv"
        )
        st.info(
            "All forecast dates have been automatically recorded "
            "in Prediction History."
        )
    except Exception as error:
        st.error(f"Forecast failed: {error}")
st.divider()
st.caption(
    "Number of Orders Prediction | Forecasting Module"
)
