
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DAILY_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"
TRANSACTIONS_PATH = BASE_DIR / "dataset" / "processed" / "cleaned_transactions.csv"

REPORT_DIR = BASE_DIR / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("NUMBER OF ORDERS PREDICTION")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\n1. Loading processed datasets...")

if not DAILY_PATH.exists() or not TRANSACTIONS_PATH.exists():
    raise FileNotFoundError(
        "Processed datasets missing. Run data_preprocessing.py first."
    )

daily = pd.read_csv(DAILY_PATH, parse_dates=["Date"])
transactions = pd.read_csv(
    TRANSACTIONS_PATH,
    parse_dates=["InvoiceDate", "Date"]
)

daily = daily.sort_values("Date")

print("Daily dataset shape:", daily.shape)
print("Transaction dataset shape:", transactions.shape)

# --------------------------------------------------
# 2. BASIC STATISTICAL ANALYSIS
# --------------------------------------------------

print("\n2. DAILY ORDER STATISTICS")

print(daily["NumberOfOrders"].describe())

print("\nTotal orders:", daily["NumberOfOrders"].sum())
print("Average daily orders:", round(daily["NumberOfOrders"].mean(), 2))
print("Maximum daily orders:", daily["NumberOfOrders"].max())
print("Minimum daily orders:", daily["NumberOfOrders"].min())

# --------------------------------------------------
# 3. DAILY ORDER TREND
# --------------------------------------------------

print("\n3. Analyzing daily order trends...")

plt.figure(figsize=(15, 6))

plt.plot(
    daily["Date"],
    daily["NumberOfOrders"],
    linewidth=1.5
)

plt.title("Daily Customer Orders Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Orders")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(REPORT_DIR / "daily_order_trend.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. MONTHLY ORDER TREND
# --------------------------------------------------

print("4. Analyzing monthly trends...")

monthly = (
    daily.set_index("Date")["NumberOfOrders"]
    .resample("ME")
    .sum()
)

plt.figure(figsize=(12, 6))

monthly.plot(kind="bar")

plt.title("Monthly Order Volume")
plt.xlabel("Month")
plt.ylabel("Total Orders")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(REPORT_DIR / "monthly_order_trend.png", dpi=300)
plt.close()

print("\nMonthly orders:")
print(monthly.to_string())

# --------------------------------------------------
# 5. WEEKDAY ANALYSIS
# --------------------------------------------------

print("\n5. Analyzing weekday patterns...")

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_analysis = (
    daily.groupby("DayOfWeek")["NumberOfOrders"]
    .mean()
    .reindex(range(7))
)

plt.figure(figsize=(11, 6))

sns.barplot(
    x=weekday_names,
    y=weekday_analysis.values
)

plt.title("Average Orders by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Orders")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(REPORT_DIR / "weekday_order_analysis.png", dpi=300)
plt.close()

print("\nAverage orders by weekday:")
print(weekday_analysis.rename(index=dict(enumerate(weekday_names))))

# --------------------------------------------------
# 6. DAILY ORDER DISTRIBUTION
# --------------------------------------------------

print("\n6. Analyzing order distribution...")

plt.figure(figsize=(10, 6))

sns.histplot(
    daily["NumberOfOrders"],
    bins=30,
    kde=True
)

plt.title("Distribution of Daily Orders")
plt.xlabel("Number of Orders")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(REPORT_DIR / "order_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 7. TOP PRODUCTS
# --------------------------------------------------

print("\n7. Identifying top products...")

top_products = (
    transactions.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 7))

sns.barplot(
    x=top_products.values,
    y=top_products.index
)

plt.title("Top 10 Products by Quantity Sold")
plt.xlabel("Total Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()

plt.savefig(REPORT_DIR / "top_products.png", dpi=300)
plt.close()

print("\nTop 10 products:")
print(top_products.to_string())

# --------------------------------------------------
# 8. REVENUE ANALYSIS
# --------------------------------------------------

print("\n8. Analyzing revenue trends...")

plt.figure(figsize=(15, 6))

plt.plot(
    daily["Date"],
    daily["TotalRevenue"],
    linewidth=1.5
)

plt.title("Daily Revenue Trend")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(REPORT_DIR / "daily_revenue_trend.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. CORRELATION ANALYSIS
# --------------------------------------------------

print("\n9. Analyzing numerical correlations...")

numeric_columns = [
    "NumberOfOrders",
    "TotalQuantity",
    "TotalRevenue",
    "UniqueProducts",
    "UniqueCustomers",
    "AveragePrice"
]

correlation = daily[numeric_columns].corr()

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Daily Numerical Features")
plt.tight_layout()

plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

print("\nCorrelation matrix:")
print(correlation.round(3).to_string())

# --------------------------------------------------
# 10. MONTHLY SEASONALITY
# --------------------------------------------------

print("\n10. Analyzing monthly seasonality...")

monthly_average = (
    daily.groupby("Month")["NumberOfOrders"]
    .mean()
    .reindex(range(1, 13))
)

plt.figure(figsize=(11, 6))

sns.lineplot(
    x=monthly_average.index,
    y=monthly_average.values,
    marker="o"
)

plt.title("Average Daily Orders by Month")
plt.xlabel("Month")
plt.ylabel("Average Daily Orders")
plt.xticks(range(1, 13))
plt.tight_layout()

plt.savefig(REPORT_DIR / "monthly_seasonality.png", dpi=300)
plt.close()

# --------------------------------------------------
# 11. SAVE EDA SUMMARY
# --------------------------------------------------

summary = f"""
NUMBER OF ORDERS PREDICTION
EXPLORATORY DATA ANALYSIS REPORT
===========================================

Total daily observations: {len(daily)}

Total customer orders: {daily['NumberOfOrders'].sum():,}

Average daily orders: {daily['NumberOfOrders'].mean():.2f}

Maximum daily orders: {daily['NumberOfOrders'].max()}

Minimum daily orders: {daily['NumberOfOrders'].min()}

Total revenue: {daily['TotalRevenue'].sum():,.2f}

Highest order month:
{monthly.idxmax()}

Lowest order month:
{monthly.idxmin()}

Highest average weekday:
{weekday_analysis.idxmax()}

Lowest average weekday:
{weekday_analysis.idxmin()}

EDA visualizations saved in:
{REPORT_DIR}

===========================================
EDA COMPLETED SUCCESSFULLY
"""

summary_path = REPORT_DIR / "eda_summary.txt"
summary_path.write_text(summary, encoding="utf-8")

print("\n" + summary)

print("\nGENERATED VISUALIZATIONS:")

for file in sorted(REPORT_DIR.glob("*.png")):
    print(file.name)

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")
