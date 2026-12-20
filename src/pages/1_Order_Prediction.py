import streamlit as st
import pandas as pd
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from prediction import predict_orders, history
from prediction_history import save_prediction_records
st.set_page_config(
    page_title="Order Prediction",
    page_icon="📊",
    layout="wide"
)
st.title("Daily Order Prediction")
st.caption(
    "Predict future customer orders using the trained Machine Learning model."
)
st.divider()
latest_date = history["Date"].max().date()
st.info(f"Latest historical date: {latest_date}")
selected_date = st.date_input(
    "Select Future Prediction Date",
    value=latest_date + pd.Timedelta(days=1),
    min_value=latest_date + pd.Timedelta(days=1)
)
if st.button("Predict Number of Orders", type="primary"):
    try:
        with st.spinner("Predicting customer orders..."):
            prediction = predict_orders(
                selected_date.strftime("%Y-%m-%d")
            )
        # Automatically save prediction history.
        record = pd.DataFrame([{
            "Date": selected_date,
            "PredictedOrders": prediction
        }])
        save_prediction_records(
            record,
            "Daily"
        )
        st.success(
            "Prediction completed and saved to Prediction History!"
        )
        col1, col2 = st.columns(2)
        col1.metric(
            "Predicted Number of Orders",
            f"{prediction:,}"
        )
        col2.metric(
            "Prediction Date",
            selected_date.strftime("%d %B %Y")
        )
        st.divider()
        st.subheader("Prediction Summary")
        st.write(
            f"The model predicts approximately **{prediction:,} orders** "
            f"for {selected_date.strftime('%d %B %Y')}."
        )
        st.info(
            "This prediction has been automatically recorded "
            "in the Prediction History module."
        )
    except Exception as error:
        st.error(f"Prediction failed: {error}")
st.divider()
st.caption(
    "Number of Orders Prediction | Daily Forecasting"
)
