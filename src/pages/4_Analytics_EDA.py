
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Analytics & EDA | Number of Orders Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[2]

DAILY_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"

TRANSACTIONS_PATH = (
    BASE_DIR / "dataset" / "processed" / "cleaned_transactions.csv"
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 Analytics & Exploratory Data Analysis")

st.caption(
    "Explore historical order trends, product performance and revenue patterns."
)

st.divider()


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_daily_data():

    if not DAILY_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(DAILY_PATH)

    df.columns = df.columns.astype(str).str.strip()

    if "Date" not in df.columns:
        return pd.DataFrame()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df = df.dropna(subset=["Date"])

    if "NumberOfOrders" in df.columns:
        df["NumberOfOrders"] = pd.to_numeric(
            df["NumberOfOrders"],
            errors="coerce"
        )

    return df.sort_values("Date")


@st.cache_data
def load_transaction_data():

    if not TRANSACTIONS_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(TRANSACTIONS_PATH)

    df.columns = df.columns.astype(str).str.strip()

    return df


daily_df = load_daily_data()

transaction_df = load_transaction_data()


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

if daily_df.empty:

    st.error("Daily orders dataset could not be loaded.")

    st.write("Expected dataset location:")

    st.code(str(DAILY_PATH))

    st.stop()


if "NumberOfOrders" not in daily_df.columns:

    st.error(
        "NumberOfOrders column is missing from daily_orders.csv."
    )

    st.stop()


# --------------------------------------------------
# BUSINESS OVERVIEW
# --------------------------------------------------

st.header("1. Business Overview")

total_orders = daily_df["NumberOfOrders"].sum()

average_orders = daily_df["NumberOfOrders"].mean()

highest_orders = daily_df["NumberOfOrders"].max()

total_revenue = 0

if "TotalRevenue" in daily_df.columns:

    daily_df["TotalRevenue"] = pd.to_numeric(
        daily_df["TotalRevenue"],
        errors="coerce"
    )

    total_revenue = daily_df["TotalRevenue"].sum()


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

st.caption(
    f"Dataset Period: {daily_df['Date'].min().date()} "
    f"to {daily_df['Date'].max().date()}"
)

st.divider()


# --------------------------------------------------
# DAILY ORDER TREND
# --------------------------------------------------

st.header("2. Daily Order Trend")

fig_daily = px.line(
    daily_df,
    x="Date",
    y="NumberOfOrders",
    title="Daily Number of Orders",
    labels={
        "Date": "Date",
        "NumberOfOrders": "Number of Orders"
    }
)

fig_daily.update_layout(
    hovermode="x unified"
)

st.plotly_chart(
    fig_daily,
    use_container_width=True
)


# --------------------------------------------------
# MONTHLY ORDER ANALYSIS
# --------------------------------------------------

st.header("3. Monthly Order Analysis")

monthly_df = daily_df.copy()

monthly_df["Month"] = (
    monthly_df["Date"].dt.to_period("M").astype(str)
)

monthly_summary = (
    monthly_df.groupby("Month", as_index=False)
    .agg(
        NumberOfOrders=("NumberOfOrders", "sum")
    )
)

fig_monthly = px.bar(
    monthly_summary,
    x="Month",
    y="NumberOfOrders",
    title="Total Orders by Month",
    text_auto=True,
    labels={
        "Month": "Month",
        "NumberOfOrders": "Total Orders"
    }
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True
)


# --------------------------------------------------
# WEEKDAY ANALYSIS
# --------------------------------------------------

st.header("4. Day-of-Week Analysis")

weekday_df = daily_df.copy()

weekday_df["DayName"] = (
    weekday_df["Date"].dt.day_name()
)

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_summary = (
    weekday_df.groupby("DayName", as_index=False)
    .agg(
        AverageOrders=("NumberOfOrders", "mean")
    )
)

weekday_summary["DayName"] = pd.Categorical(
    weekday_summary["DayName"],
    categories=weekday_order,
    ordered=True
)

weekday_summary = weekday_summary.sort_values(
    "DayName"
)

fig_weekday = px.bar(
    weekday_summary,
    x="DayName",
    y="AverageOrders",
    title="Average Orders by Day of Week",
    text_auto=".2f",
    labels={
        "DayName": "Day",
        "AverageOrders": "Average Orders"
    }
)

st.plotly_chart(
    fig_weekday,
    use_container_width=True
)


# --------------------------------------------------
# REVENUE ANALYSIS
# --------------------------------------------------

if "TotalRevenue" in daily_df.columns:

    st.header("5. Revenue Analysis")

    revenue_df = daily_df.copy()

    revenue_df["Month"] = (
        revenue_df["Date"].dt.to_period("M").astype(str)
    )

    monthly_revenue = (
        revenue_df.groupby("Month", as_index=False)
        .agg(
            TotalRevenue=("TotalRevenue", "sum")
        )
    )

    fig_revenue = px.line(
        monthly_revenue,
        x="Month",
        y="TotalRevenue",
        markers=True,
        title="Monthly Revenue Trend",
        labels={
            "Month": "Month",
            "TotalRevenue": "Revenue (£)"
        }
    )

    st.plotly_chart(
        fig_revenue,
        use_container_width=True
    )

else:

    st.info(
        "Revenue information is not available in the daily dataset."
    )


st.divider()


# --------------------------------------------------
# TOP PRODUCT ANALYSIS
# --------------------------------------------------

st.header("6. Top Product Analysis")

if (
    not transaction_df.empty
    and "StockCode" in transaction_df.columns
    and "Quantity" in transaction_df.columns
):

    product_column = (
        "Description"
        if "Description" in transaction_df.columns
        else "StockCode"
    )

    transaction_df["Quantity"] = pd.to_numeric(
        transaction_df["Quantity"],
        errors="coerce"
    )

    product_summary = (
        transaction_df.dropna(subset=["Quantity"])
        .groupby(product_column, as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum")
        )
        .sort_values(
            "TotalQuantity",
            ascending=False
        )
        .head(10)
    )

    fig_products = px.bar(
        product_summary,
        x="TotalQuantity",
        y=product_column,
        orientation="h",
        title="Top 10 Products by Quantity Sold",
        labels={
            "TotalQuantity": "Quantity Sold",
            product_column: "Product"
        }
    )

    fig_products.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig_products,
        use_container_width=True
    )

else:

    st.warning(
        "Cleaned transaction data is unavailable. "
        "Product analysis cannot be displayed."
    )


st.divider()


# --------------------------------------------------
# DAILY ORDERS TABLE
# --------------------------------------------------

st.header("7. Recent Daily Orders")

st.dataframe(
    daily_df.tail(30),
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# DOWNLOAD
# --------------------------------------------------

st.header("8. Download Analytics Data")

st.download_button(
    label="Download Daily Orders CSV",
    data=daily_df.to_csv(index=False).encode("utf-8"),
    file_name="daily_orders_analytics.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.success("Analytics & EDA page loaded successfully.")

st.caption(
    "Number of Orders Prediction | Historical Data Analysis"
)
