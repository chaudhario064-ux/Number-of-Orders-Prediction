
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Prediction History",
    page_icon="📜",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = BASE_DIR / "outputs" / "prediction_history.csv"

st.title("📜 Prediction History")
st.caption("View, manage and download previously generated order predictions.")


# --------------------------------------------------
# CREATE OUTPUT DIRECTORY
# --------------------------------------------------

HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD HISTORY
# --------------------------------------------------

@st.cache_data
def load_history():
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)

    return pd.DataFrame(
        columns=[
            "PredictionDate",
            "TargetDate",
            "PredictedOrders",
            "PredictionType"
        ]
    )


history_df = load_history()


# --------------------------------------------------
# ADD NEW PREDICTION
# --------------------------------------------------

st.subheader("1. Add Prediction Record")

with st.form("prediction_history_form"):

    target_date = st.date_input("Target Date")

    predicted_orders = st.number_input(
        "Predicted Number of Orders",
        min_value=0,
        step=1
    )

    prediction_type = st.selectbox(
        "Prediction Type",
        ["Daily", "Weekly Forecast", "Monthly Forecast", "Batch"]
    )

    submitted = st.form_submit_button("Save Prediction")

    if submitted:

        new_record = pd.DataFrame([{
            "PredictionDate": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "TargetDate": str(target_date),
            "PredictedOrders": int(predicted_orders),
            "PredictionType": prediction_type
        }])

        if HISTORY_PATH.exists():
            existing = pd.read_csv(HISTORY_PATH)
            updated = pd.concat(
                [existing, new_record],
                ignore_index=True
            )
        else:
            updated = new_record

        updated.to_csv(HISTORY_PATH, index=False)

        st.success("Prediction record saved successfully!")
        st.cache_data.clear()
        st.rerun()


# --------------------------------------------------
# HISTORY TABLE
# --------------------------------------------------

st.divider()
st.subheader("2. All Prediction Records")

history_df = load_history()

if history_df.empty:

    st.info("No prediction history available yet.")

else:

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", len(history_df))

    col2.metric(
        "Average Predicted Orders",
        f"{pd.to_numeric(history_df['PredictedOrders'], errors='coerce').mean():.2f}"
    )

    col3.metric(
        "Highest Predicted Orders",
        f"{pd.to_numeric(history_df['PredictedOrders'], errors='coerce').max():.0f}"
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # FILTER
    # --------------------------------------------------

    st.subheader("3. Filter Prediction History")

    if "PredictionType" in history_df.columns:

        available_types = history_df["PredictionType"].dropna().unique().tolist()

        selected_types = st.multiselect(
            "Select Prediction Type",
            available_types,
            default=available_types
        )

        filtered_df = history_df[
            history_df["PredictionType"].isin(selected_types)
        ]

    else:
        filtered_df = history_df.copy()

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # CHART
    # --------------------------------------------------

    st.subheader("4. Prediction History Chart")

    chart_df = filtered_df.copy()

    chart_df["PredictedOrders"] = pd.to_numeric(
        chart_df["PredictedOrders"],
        errors="coerce"
    )

    fig = st.line_chart(
        chart_df,
        x="TargetDate",
        y="PredictedOrders"
    )


    # --------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------

    st.subheader("5. Download History")

    st.download_button(
        "Download Prediction History CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv"
    )


    # --------------------------------------------------
    # DELETE HISTORY
    # --------------------------------------------------

    st.divider()
    st.subheader("6. Clear Prediction History")

    confirm_delete = st.checkbox(
        "I understand that this will permanently delete all prediction history."
    )

    if st.button(
        "Delete All History",
        disabled=not confirm_delete
    ):

        HISTORY_PATH.unlink(missing_ok=True)

        st.success("Prediction history deleted.")
        st.cache_data.clear()
        st.rerun()


st.divider()
st.caption("Number of Orders Prediction | Prediction History")
