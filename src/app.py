
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Number of Orders Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"


# --------------------------------------------------
# PROFESSIONAL CORPORATE THEME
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

header[data-testid="stHeader"] {
    background-color: #f6f8fb;
}

[data-testid="stSidebar"] {
    background-color: #172b4d;
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

[data-testid="stSidebar"] hr {
    border-color: #344966;
}

.main-heading {
    font-size: 30px;
    font-weight: 650;
    color: #172b4d;
    margin-bottom: 4px;
}

.main-subheading {
    font-size: 14px;
    color: #718096;
    margin-bottom: 26px;
}

.section-heading {
    color: #203653;
    font-size: 19px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 12px;
}

.info-card {
    background: #ffffff;
    border: 1px solid #e4eaf1;
    border-radius: 7px;
    padding: 15px 18px;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 17px 18px;
    box-shadow: 0 1px 3px rgba(20, 40, 70, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #68788d;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #1d3557;
    font-size: 25px;
    font-weight: 650;
}

[data-testid="stMetricDelta"] {
    font-size: 12px;
}

.stButton > button {
    background-color: #245b9e;
    color: white;
    border: 1px solid #245b9e;
    border-radius: 5px;
}

.stButton > button:hover {
    background-color: #194779;
    color: white;
    border-color: #194779;
}

[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 7px;
}

h1, h2, h3 {
    color: #203653;
}

hr {
    border-color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")


if not DATA_PATH.exists():
    st.error("Daily orders dataset not found.")
    st.info("Please run src/data_preprocessing.py first.")
    st.stop()

df = load_data()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown(
    "<h2 style='color:white;'>📦 Order Prediction</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("Retail Demand Forecasting System")

st.sidebar.divider()

st.sidebar.markdown("### Dashboard")
st.sidebar.write("Historical order analysis")
st.sidebar.write("Demand trends and statistics")

st.sidebar.divider()

st.sidebar.markdown("### Dataset Details")
st.sidebar.write(f"Records: {len(df):,}")
st.sidebar.write(f"Start: {df['Date'].min().date()}")
st.sidebar.write(f"End: {df['Date'].max().date()}")

st.sidebar.divider()

st.sidebar.caption(
    "Developed using Python, Streamlit and Machine Learning."
)


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-heading">Number of Orders Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subheading">'
    'Historical retail demand analysis and order forecasting'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# KPI METRICS
# --------------------------------------------------

total_orders = df["NumberOfOrders"].sum()
average_orders = df["NumberOfOrders"].mean()
highest_orders = df["NumberOfOrders"].max()
total_revenue = df["TotalRevenue"].sum()

st.markdown(
    '<div class="section-heading">Business Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Orders",
    f"{total_orders:,.0f}"
)

col2.metric(
    "Average Daily Orders",
    f"{average_orders:,.2f}"
)

col3.metric(
    "Highest Daily Orders",
    f"{highest_orders:,.0f}"
)

col4.metric(
    "Total Revenue",
    f"£{total_revenue:,.2f}"
)


st.divider()


# --------------------------------------------------
# DAILY ORDER TREND
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Daily Order Trend</div>',
    unsafe_allow_html=True
)

fig = px.line(
    df,
    x="Date",
    y="NumberOfOrders",
    labels={
        "Date": "Date",
        "NumberOfOrders": "Number of Orders"
    }
)

fig.update_traces(
    line=dict(color="#2864a5", width=2)
)

fig.update_layout(
    height=370,
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(color="#40536b"),
    margin=dict(l=20, r=20, t=25, b=20),
    hovermode="x unified",
    xaxis=dict(showgrid=False),
    yaxis=dict(
        title="Number of Orders",
        gridcolor="#edf1f5"
    )
)

st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# MONTHLY AND WEEKDAY ANALYSIS
# --------------------------------------------------

left_col, right_col = st.columns(2)

with left_col:

    st.markdown(
        '<div class="section-heading">Monthly Order Analysis</div>',
        unsafe_allow_html=True
    )

    monthly_df = df.copy()
    monthly_df["Month"] = (
        monthly_df["Date"].dt.to_period("M").astype(str)
    )

    monthly_orders = (
        monthly_df.groupby("Month", as_index=False)
        ["NumberOfOrders"].sum()
    )

    fig_monthly = px.bar(
        monthly_orders,
        x="Month",
        y="NumberOfOrders",
        labels={
            "Month": "Month",
            "NumberOfOrders": "Total Orders"
        }
    )

    fig_monthly.update_traces(
        marker_color="#4779ad"
    )

    fig_monthly.update_layout(
        height=340,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#40536b"),
        margin=dict(l=15, r=15, t=20, b=15),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#edf1f5")
    )

    st.plotly_chart(fig_monthly, width="stretch")


with right_col:

    st.markdown(
        '<div class="section-heading">Weekday Analysis</div>',
        unsafe_allow_html=True
    )

    weekday_df = df.copy()
    weekday_df["Weekday"] = (
        weekday_df["Date"].dt.day_name()
    )

    weekday_avg = (
        weekday_df.groupby("Weekday", as_index=False)
        ["NumberOfOrders"].mean()
    )

    weekday_avg["Weekday"] = pd.Categorical(
        weekday_avg["Weekday"],
        categories=[
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        ordered=True
    )

    weekday_avg = weekday_avg.sort_values("Weekday")

    fig_weekday = px.bar(
        weekday_avg,
        x="Weekday",
        y="NumberOfOrders",
        labels={
            "Weekday": "Day",
            "NumberOfOrders": "Average Orders"
        }
    )

    fig_weekday.update_traces(
        marker_color="#6b91b8"
    )

    fig_weekday.update_layout(
        height=340,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#40536b"),
        margin=dict(l=15, r=15, t=20, b=15),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#edf1f5")
    )

    st.plotly_chart(fig_weekday, width="stretch")


# --------------------------------------------------
# RECENT ORDER RECORDS
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">Recent Order Records</div>',
    unsafe_allow_html=True
)

recent_data = (
    df.tail(15)
    .sort_values("Date", ascending=False)
)

st.dataframe(
    recent_data,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Retail Demand Forecasting System"
)
