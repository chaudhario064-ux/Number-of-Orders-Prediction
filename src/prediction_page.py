
import streamlit as st
import pandas as pd
import sys

from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from prediction import predict_orders, history


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Order Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CORPORATE CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f6f8fb;
    color: #263445;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

[data-testid="stSidebar"] {
    background-color: #172b4d;
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

.page-title {
    font-size: 29px;
    font-weight: 650;
    color: #172b4d;
    margin-bottom: 5px;
}

.page-description {
    font-size: 14px;
    color: #718096;
    margin-bottom: 25px;
}

.section-title {
    font-size: 19px;
    font-weight: 600;
    color: #203653;
    margin-bottom: 12px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #68788d;
}

[data-testid="stMetricValue"] {
    color: #1d3557;
    font-weight: 650;
}

.stButton > button {
    background-color: #245b9e;
    color: white;
    border: 1px solid #245b9e;
    border-radius: 5px;
    padding: 9px 18px;
    font-weight: 500;
}

.stButton > button:hover {
    background-color: #194779;
    color: white;
    border-color: #194779;
}

hr {
    border-color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown(
    "<h2 style='color:white;'>📦 Order Prediction</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("Retail Demand Forecasting System")

st.sidebar.divider()

st.sidebar.markdown("### Daily Prediction")
st.sidebar.write("Predict future customer orders.")

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.write("Machine Learning based prediction")
st.sidebar.write("Historical retail transaction data")

st.sidebar.divider()

st.sidebar.caption("Python | Streamlit | Scikit-learn")


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.markdown(
    '<div class="page-title">Daily Order Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="page-description">'
    'Estimate future customer demand using the trained prediction model.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# HISTORICAL INFORMATION
# --------------------------------------------------

if history.empty:
    st.error("Historical order data is not available.")
    st.stop()

latest_date = pd.to_datetime(history["Date"]).max().date()

st.markdown(
    '<div class="section-title">Historical Data Information</div>',
    unsafe_allow_html=True
)

info_col1, info_col2 = st.columns(2)

with info_col1:
    st.metric(
        "Latest Historical Date",
        latest_date.strftime("%d %b %Y")
    )

with info_col2:
    st.metric(
        "Available Historical Records",
        f"{len(history):,}"
    )


st.divider()


# --------------------------------------------------
# PREDICTION INPUT
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Prediction Details</div>',
    unsafe_allow_html=True
)

st.write(
    "Select a future date to estimate the expected number of customer orders."
)

selected_date = st.date_input(
    "Select Future Prediction Date",
    value=latest_date + pd.Timedelta(days=1),
    min_value=latest_date + pd.Timedelta(days=1)
)

st.caption(
    "Select a date after the latest available historical date."
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Generate Order Prediction", type="primary"):

    try:

        with st.spinner("Analyzing historical data and generating prediction..."):

            prediction = predict_orders(
                selected_date.strftime("%Y-%m-%d")
            )

        st.success("Prediction generated successfully.")

        st.divider()

        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Predicted Number of Orders",
                f"{prediction:,}"
            )

        with result_col2:
            st.metric(
                "Prediction Date",
                selected_date.strftime("%d %B %Y")
            )

        st.markdown("### Prediction Summary")

        st.write(
            f"The trained Machine Learning model estimates approximately "
            f"**{prediction:,} customer orders** for "
            f"**{selected_date.strftime('%d %B %Y')}**."
        )

        st.info(
            "This result is a model-based estimate and may differ "
            "from actual customer demand."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Daily Demand Estimation"
)
