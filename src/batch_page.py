
import streamlit as st
import pandas as pd
import sys

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from batch_prediction import batch_predict


st.set_page_config(
    page_title="Batch Prediction",
    page_icon="📁",
    layout="wide"
)

# -------------------- THEME --------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f7f9fc;
        color: #1e293b;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    h1, h2, h3 {
        color: #17365d;
        font-weight: 650;
    }

    .page-subtitle {
        color: #64748b;
        font-size: 15px;
        margin-top: -10px;
        margin-bottom: 25px;
    }

    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 17px;
        border-radius: 9px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
    }

    div[data-testid="stMetricValue"] {
        color: #17365d;
    }

    .stButton > button,
    .stDownloadButton > button {
        background-color: #17365d;
        color: white;
        border: 1px solid #17365d;
        border-radius: 7px;
        padding: 9px 20px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #244b78;
        color: white;
        border-color: #244b78;
    }

    section[data-testid="stSidebar"] {
        background-color: #17365d;
    }

    section[data-testid="stSidebar"] * {
        color: #ffffff;
    }

    hr {
        border-color: #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- PAGE HEADER --------------------

st.title("Batch Order Prediction")

st.markdown(
    '<p class="page-subtitle">'
    'Generate order predictions for multiple future dates using a CSV file.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# -------------------- INPUT SECTION --------------------

st.subheader("Upload Prediction Data")

st.info(
    "Upload a CSV file containing a Date column. "
    "Every date must be later than the latest date in the historical dataset."
)

uploaded_file = st.file_uploader(
    "Select your CSV file",
    type=["csv"],
    help="Example: Date column with future dates such as 2011-12-10."
)


if uploaded_file is not None:

    try:
        input_df = pd.read_csv(uploaded_file)

        if "Date" not in input_df.columns:
            st.error("Invalid CSV: A Date column is required.")

        elif input_df.empty:
            st.warning("The uploaded CSV is empty.")

        else:
            st.subheader("Input Data Preview")

            st.dataframe(
                input_df.head(10),
                width="stretch",
                hide_index=True
            )

            st.caption(
                f"Uploaded records: {len(input_df):,}"
            )

            st.divider()

            if st.button(
                "Generate Batch Predictions",
                type="primary",
                width="content"
            ):

                try:
                    temp_input = (
                        BASE_DIR / "outputs" / "uploaded_batch_input.csv"
                    )

                    temp_input.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    input_df.to_csv(
                        temp_input,
                        index=False
                    )

                    output_path = (
                        BASE_DIR / "outputs" / "batch_predictions.csv"
                    )

                    with st.spinner("Generating predictions..."):

                        result = batch_predict(
                            temp_input,
                            output_path
                        )

                    st.success("Batch predictions generated successfully.")

                    # -------------------- SUMMARY --------------------

                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Predicted Orders",
                        f"{result['PredictedOrders'].sum():,.0f}"
                    )

                    col2.metric(
                        "Average Daily Orders",
                        f"{result['PredictedOrders'].mean():.2f}"
                    )

                    col3.metric(
                        "Prediction Dates",
                        f"{len(result):,}"
                    )

                    # -------------------- RESULTS --------------------

                    st.divider()

                    st.subheader("Prediction Results")

                    st.dataframe(
                        result,
                        width="stretch",
                        hide_index=True
                    )

                    # -------------------- DOWNLOAD --------------------

                    csv_data = result.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_data,
                        file_name="batch_predictions.csv",
                        mime="text/csv"
                    )

                except Exception as error:
                    st.error(f"Batch prediction failed: {error}")

    except Exception as error:
        st.error(f"Unable to read CSV file: {error}")


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.subheader("Batch Prediction")

    st.write(
        "This module predicts order demand for multiple future dates."
    )

    st.divider()

    st.caption("Input format")
    st.code("Date\n2011-12-10\n2011-12-11")

    st.caption("Project: Number of Orders Prediction")
