
import streamlit as st
import pandas as pd
import plotly.express as px
import sys

from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from forecasting import forecast_orders, history


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Order Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CORPORATE THEME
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
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #68788d;
}

[data-testid="stMetricValue"] {
    color: #1d3557;
    font-weight: 650;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #245b9e;
    color: white;
    border: 1px solid #245b9e;
    border-radius: 5px;
    padding: 9px 18px;
    font-weight: 500;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #194779;
    color: white;
    border-color: #194779;
}

[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 7px;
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

st.sidebar.markdown("### Forecasting")
st.sidebar.write("Future demand estimation")
st.sidebar.write("7, 14 and 30 day forecasts")

st.sidebar.divider()

st.sidebar.markdown("### Forecast Model")
st.sidebar.write("Trained Machine Learning model")
st.sidebar.write("Historical order patterns")

st.sidebar.divider()

st.sidebar.caption("Python | Streamlit | Plotly")


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.markdown(
    '<div class="page-title">Order Forecasting</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="page-description">'
    'Estimate future retail demand over selected forecasting periods.'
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
    '<div class="section-title">Historical Data Overview</div>',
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
        "Historical Records",
        f"{len(history):,}"
    )


st.divider()


# --------------------------------------------------
# FORECAST SETTINGS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Forecast Configuration</div>',
    unsafe_allow_html=True
)

st.write(
    "Choose the number of future days for which you want to estimate orders."
)

forecast_days = st.selectbox(
    "Forecast Period",
    options=[7, 14, 30],
    format_func=lambda x: f"{x} Days"
)

st.caption(
    "The forecast starts from the day after the latest historical date."
)


# --------------------------------------------------
# GENERATE FORECAST
# --------------------------------------------------

if st.button("Generate Forecast", type="primary"):

    try:

        with st.spinner("Generating future order forecasts..."):

            forecast = forecast_orders(forecast_days)

        if forecast.empty:
            st.warning("No forecast records were generated.")
            st.stop()

        forecast = forecast.copy()
        forecast["Date"] = pd.to_datetime(forecast["Date"])

        total_predicted = forecast["PredictedOrders"].sum()
        average_predicted = forecast["PredictedOrders"].mean()
        highest_predicted = forecast["PredictedOrders"].max()

        st.success("Forecast generated successfully.")

        st.divider()

        # ------------------------------------------
        # FORECAST SUMMARY
        # ------------------------------------------

        st.markdown(
            '<div class="section-title">Forecast Summary</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predicted Orders",
            f"{total_predicted:,.0f}"
        )

        col2.metric(
            "Average Daily Orders",
            f"{average_predicted:,.2f}"
        )

        col3.metric(
            "Highest Daily Prediction",
            f"{highest_predicted:,.0f}"
        )

        st.divider()

        # ------------------------------------------
        # FORECAST CHART
        # ------------------------------------------

        st.markdown(
            '<div class="section-title">Forecast Visualization</div>',
            unsafe_allow_html=True
        )

        fig = px.line(
            forecast,
            x="Date",
            y="PredictedOrders",
            markers=True,
            labels={
                "Date": "Forecast Date",
                "PredictedOrders": "Predicted Orders"
            }
        )

        fig.update_traces(
            line=dict(color="#2864a5", width=2.5),
            marker=dict(size=7)
        )

        fig.update_layout(
            height=390,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#40536b"),
            margin=dict(l=20, r=20, t=25, b=20),
            hovermode="x unified",
            xaxis=dict(showgrid=False),
            yaxis=dict(
                title="Predicted Orders",
                gridcolor="#edf1f5"
            )
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        # ------------------------------------------
        # FORECAST TABLE
        # ------------------------------------------

        st.markdown(
            '<div class="section-title">Forecast Records</div>',
            unsafe_allow_html=True
        )

        display_forecast = forecast.copy()
        display_forecast["Date"] = (
            display_forecast["Date"].dt.strftime("%d %b %Y")
        )

        st.dataframe(
            display_forecast,
            width="stretch",
            hide_index=True
        )

        # ------------------------------------------
        # DOWNLOAD
        # ------------------------------------------

        csv_data = forecast.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Forecast CSV",
            data=csv_data,
            file_name=f"order_forecast_{forecast_days}_days.csv",
            mime="text/csv"
        )

        st.caption(
            "Forecast values are estimates generated by the trained model."
        )

    except Exception as error:

        st.error(f"Forecast failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Demand Forecasting Module"
)
