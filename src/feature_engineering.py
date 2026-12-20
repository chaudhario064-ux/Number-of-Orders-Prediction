
import pandas as pd
import numpy as np
import holidays
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed" / "daily_orders.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_PATH = OUTPUT_DIR / "orders_features.csv"
WEEKLY_PATH = OUTPUT_DIR / "weekly_orders_features.csv"

print("=" * 65)
print("NUMBER OF ORDERS PREDICTION")
print("ADVANCED FEATURE ENGINEERING")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DAILY DATA
# --------------------------------------------------

print("\n1. Loading daily order dataset...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "daily_orders.csv not found. Run data_preprocessing.py first."
    )

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["Date"]
)

df = df.sort_values("Date").reset_index(drop=True)

print("Original records:", len(df))

# --------------------------------------------------
# 2. CALENDAR FEATURES
# --------------------------------------------------

print("\n2. Creating calendar features...")

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["DayOfYear"] = df["Date"].dt.dayofyear
df["Quarter"] = df["Date"].dt.quarter
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

df["IsMonthStart"] = (
    df["Date"].dt.is_month_start
).astype(int)

df["IsMonthEnd"] = (
    df["Date"].dt.is_month_end
).astype(int)

# Cyclical calendar features
df["Month_Sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

df["DayOfWeek_Sin"] = np.sin(
    2 * np.pi * df["DayOfWeek"] / 7
)

df["DayOfWeek_Cos"] = np.cos(
    2 * np.pi * df["DayOfWeek"] / 7
)

# --------------------------------------------------
# 3. UK PUBLIC HOLIDAY FEATURES
# --------------------------------------------------

print("\n3. Creating public holiday features...")

uk_holidays = holidays.UK(
    years=range(
        df["Date"].dt.year.min(),
        df["Date"].dt.year.max() + 1
    )
)

df["IsHoliday"] = (
    df["Date"].dt.date
    .isin(uk_holidays)
).astype(int)

print("Holiday dates identified:", df["IsHoliday"].sum())

# --------------------------------------------------
# 4. LAG FEATURES
# --------------------------------------------------

print("\n4. Creating historical lag features...")

target = "NumberOfOrders"

lag_periods = [1, 2, 3, 7, 14, 30]

for lag in lag_periods:
    df[f"Orders_Lag_{lag}"] = df[target].shift(lag)

# Historical quantity, revenue and price
historical_columns = [
    "TotalQuantity",
    "TotalRevenue",
    "AveragePrice"
]

for column in historical_columns:
    for lag in [1, 7]:
        df[f"{column}_Lag_{lag}"] = df[column].shift(lag)

# --------------------------------------------------
# 5. MOVING AVERAGE FEATURES
# --------------------------------------------------

print("\n5. Creating moving average features...")

# Shift first to prevent current-day information leakage.
past_orders = df[target].shift(1)

df["Rolling_Mean_7"] = (
    past_orders.rolling(window=7).mean()
)

df["Rolling_Mean_14"] = (
    past_orders.rolling(window=14).mean()
)

df["Rolling_Mean_30"] = (
    past_orders.rolling(window=30).mean()
)

df["Rolling_Std_7"] = (
    past_orders.rolling(window=7).std()
)

df["Rolling_Std_30"] = (
    past_orders.rolling(window=30).std()
)

# --------------------------------------------------
# 6. WEEKLY HISTORICAL FEATURES
# --------------------------------------------------

print("\n6. Creating weekly historical features...")

df["Orders_Lag_Weekly"] = df[target].shift(7)

# --------------------------------------------------
# 7. REMOVE ROWS WITHOUT HISTORICAL DATA
# --------------------------------------------------

print("\n7. Removing initial rows without sufficient history...")

original_count = len(df)

df = df.dropna().reset_index(drop=True)

removed_count = original_count - len(df)

print("Initial rows removed:", removed_count)
print("Remaining records:", len(df))

# --------------------------------------------------
# 8. VALIDATE FEATURES
# --------------------------------------------------

print("\n8. Validating generated features...")

if df.isnull().sum().sum() != 0:
    raise ValueError("Missing values remain in feature dataset.")

if not np.isfinite(
    df.select_dtypes(include=np.number).to_numpy()
).all():
    raise ValueError("Infinite values detected in feature dataset.")

# --------------------------------------------------
# 9. SAVE DAILY FEATURE DATASET
# --------------------------------------------------

print("\n9. Saving daily feature dataset...")

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 10. CREATE WEEKLY DATASET
# --------------------------------------------------

print("\n10. Creating weekly order dataset...")

weekly = (
    df.set_index("Date")
    .resample("W-SUN")
    .agg(
        NumberOfOrders=("NumberOfOrders", "sum"),
        TotalQuantity=("TotalQuantity", "sum"),
        TotalRevenue=("TotalRevenue", "sum"),
        UniqueProducts=("UniqueProducts", "sum"),
        UniqueCustomers=("UniqueCustomers", "sum"),
        AveragePrice=("AveragePrice", "mean")
    )
    .reset_index()
)

weekly["Year"] = weekly["Date"].dt.year
weekly["Month"] = weekly["Date"].dt.month
weekly["Quarter"] = weekly["Date"].dt.quarter
weekly["WeekOfYear"] = (
    weekly["Date"].dt.isocalendar().week.astype(int)
)

weekly["IsWeekend"] = 0

for lag in [1, 2, 4]:
    weekly[f"Orders_Lag_{lag}"] = (
        weekly["NumberOfOrders"].shift(lag)
    )

past_weekly_orders = weekly["NumberOfOrders"].shift(1)

weekly["Rolling_Mean_4"] = (
    past_weekly_orders.rolling(4).mean()
)

weekly["Rolling_Mean_8"] = (
    past_weekly_orders.rolling(8).mean()
)

weekly["Rolling_Mean_12"] = (
    past_weekly_orders.rolling(12).mean()
)

weekly = weekly.dropna().reset_index(drop=True)

weekly.to_csv(
    WEEKLY_PATH,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 11. GENERATE FEATURE REPORT
# --------------------------------------------------

report = f"""
NUMBER OF ORDERS PREDICTION
FEATURE ENGINEERING REPORT
=============================================

Original daily records: {original_count}

Rows removed due to insufficient history: {removed_count}

Final daily feature records: {len(df)}

Daily features created:

Calendar:
- Year
- Month
- Day
- DayOfWeek
- DayOfYear
- Quarter
- WeekOfYear
- IsWeekend
- IsMonthStart
- IsMonthEnd
- Month_Sin
- Month_Cos
- DayOfWeek_Sin
- DayOfWeek_Cos

Holiday:
- IsHoliday (UK public holidays)

Lag:
- Orders_Lag_1
- Orders_Lag_2
- Orders_Lag_3
- Orders_Lag_7
- Orders_Lag_14
- Orders_Lag_30

Rolling:
- Rolling_Mean_7
- Rolling_Mean_14
- Rolling_Mean_30
- Rolling_Std_7
- Rolling_Std_30

Weekly feature records: {len(weekly)}

Target variable: NumberOfOrders

Campaign and discount information:
Not available in original dataset.

All lag and rolling features use historical observations only.

=============================================
FEATURE ENGINEERING COMPLETED
"""

report_path = (
    BASE_DIR / "reports" / "feature_engineering_report.txt"
)

report_path.write_text(report, encoding="utf-8")

print("\nDAILY FEATURE DATASET:")
print(OUTPUT_PATH)

print("\nWEEKLY FEATURE DATASET:")
print(WEEKLY_PATH)

print("\nDaily dataset shape:", df.shape)
print("Weekly dataset shape:", weekly.shape)

print("\nDaily feature columns:")
print(df.columns.tolist())

print("\nFeature engineering completed successfully!")
