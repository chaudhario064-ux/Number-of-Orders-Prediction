
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "dataset" / "raw" / "online_retail.csv"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CLEANED_PATH = PROCESSED_DIR / "cleaned_transactions.csv"
DAILY_PATH = PROCESSED_DIR / "daily_orders.csv"
PRODUCT_DAILY_PATH = PROCESSED_DIR / "daily_product_orders.csv"
REPORT_PATH = BASE_DIR / "reports" / "data_cleaning_report.txt"

print("=" * 65)
print("NUMBER OF ORDERS PREDICTION")
print("DATA CLEANING AND PREPROCESSING")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD RAW DATA
# --------------------------------------------------

print("\n1. Loading raw dataset...")

df = pd.read_csv(
    RAW_PATH,
    encoding="utf-8-sig",
    dtype={"InvoiceNo": str, "StockCode": str}
)

original_rows = len(df)

print("Original records:", original_rows)

# --------------------------------------------------
# 2. REMOVE DUPLICATES
# --------------------------------------------------

print("\n2. Removing duplicate records...")

duplicate_count = df.duplicated().sum()
df = df.drop_duplicates().copy()

print("Duplicates removed:", duplicate_count)

# --------------------------------------------------
# 3. HANDLE MISSING VALUES
# --------------------------------------------------

print("\n3. Handling missing values...")

missing_customer_count = df["CustomerID"].isna().sum()
missing_description_count = df["Description"].isna().sum()

df["Description"] = df["Description"].fillna("Unknown Product")

df = df.dropna(
    subset=["InvoiceNo", "InvoiceDate"]
).copy()

# --------------------------------------------------
# 4. CONVERT DATA TYPES
# --------------------------------------------------

print("\n4. Converting data types...")

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce"
)

df["UnitPrice"] = pd.to_numeric(
    df["UnitPrice"],
    errors="coerce"
)

df = df.dropna(
    subset=["InvoiceDate", "Quantity", "UnitPrice"]
).copy()

# --------------------------------------------------
# 5. REMOVE CANCELLED INVOICES
# --------------------------------------------------

print("\n5. Removing cancelled invoices...")

cancelled_mask = (
    df["InvoiceNo"].str.strip().str.upper().str.startswith("C")
)

cancelled_rows = cancelled_mask.sum()

df = df.loc[~cancelled_mask].copy()

print("Cancelled transaction rows removed:", cancelled_rows)

# --------------------------------------------------
# 6. REMOVE INVALID SALES
# --------------------------------------------------

print("\n6. Removing invalid sales records...")

invalid_mask = (
    (df["Quantity"] <= 0) |
    (df["UnitPrice"] <= 0) |
    (df["InvoiceNo"].str.strip() == "") |
    (df["StockCode"].isna())
)

invalid_rows = invalid_mask.sum()

df = df.loc[~invalid_mask].copy()

print("Invalid records removed:", invalid_rows)

# --------------------------------------------------
# 7. CREATE ADDITIONAL FEATURES
# --------------------------------------------------

print("\n7. Creating transaction features...")

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

df["Date"] = df["InvoiceDate"].dt.normalize()

df["Year"] = df["InvoiceDate"].dt.year
df["Month"] = df["InvoiceDate"].dt.month
df["Day"] = df["InvoiceDate"].dt.day
df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek

df["Hour"] = df["InvoiceDate"].dt.hour

# --------------------------------------------------
# 8. SAVE CLEANED TRANSACTIONS
# --------------------------------------------------

print("\n8. Saving cleaned transactions...")

df.to_csv(
    CLEANED_PATH,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 9. CREATE DAILY ORDER DATASET
# --------------------------------------------------

print("\n9. Creating daily order dataset...")

daily_orders = (
    df.groupby("Date")
    .agg(
        NumberOfOrders=("InvoiceNo", "nunique"),
        TotalQuantity=("Quantity", "sum"),
        TotalRevenue=("TotalAmount", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        UniqueCustomers=("CustomerID", "nunique"),
        AveragePrice=("UnitPrice", "mean")
    )
    .reset_index()
)

# Include dates with zero recorded orders.
# This makes the daily time series continuous.
all_dates = pd.date_range(
    start=daily_orders["Date"].min(),
    end=daily_orders["Date"].max(),
    freq="D"
)

daily_orders["Date"] = pd.to_datetime(daily_orders["Date"])

daily_orders = (
    daily_orders
    .set_index("Date")
    .reindex(all_dates)
    .rename_axis("Date")
    .reset_index()
)

daily_orders["NumberOfOrders"] = (
    daily_orders["NumberOfOrders"].fillna(0).astype(int)
)

zero_fill_columns = [
    "TotalQuantity",
    "TotalRevenue",
    "UniqueProducts",
    "UniqueCustomers"
]

daily_orders[zero_fill_columns] = (
    daily_orders[zero_fill_columns].fillna(0)
)

daily_orders["AveragePrice"] = (
    daily_orders["AveragePrice"].fillna(0)
)

daily_orders["Year"] = daily_orders["Date"].dt.year
daily_orders["Month"] = daily_orders["Date"].dt.month
daily_orders["Day"] = daily_orders["Date"].dt.day
daily_orders["DayOfWeek"] = daily_orders["Date"].dt.dayofweek
daily_orders["IsWeekend"] = (
    daily_orders["DayOfWeek"] >= 5
).astype(int)

daily_orders.to_csv(
    DAILY_PATH,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 10. CREATE DAILY PRODUCT ORDER DATASET
# --------------------------------------------------

print("\n10. Creating product-level order dataset...")

daily_product_orders = (
    df.groupby(["Date", "StockCode", "Description"])
    .agg(
        NumberOfOrders=("InvoiceNo", "nunique"),
        TotalQuantity=("Quantity", "sum"),
        TotalRevenue=("TotalAmount", "sum"),
        AveragePrice=("UnitPrice", "mean")
    )
    .reset_index()
)

daily_product_orders.to_csv(
    PRODUCT_DAILY_PATH,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 11. GENERATE CLEANING REPORT
# --------------------------------------------------

print("\n11. Generating cleaning report...")

report = f"""
NUMBER OF ORDERS PREDICTION
DATA CLEANING REPORT
===============================================

Original transaction records: {original_rows:,}
Duplicate records removed: {duplicate_count:,}
Cancelled transaction rows removed: {cancelled_rows:,}
Invalid sales records removed: {invalid_rows:,}

Missing customer IDs in original dataset: {missing_customer_count:,}
Missing descriptions in original dataset: {missing_description_count:,}

Cleaned transaction records: {len(df):,}

Unique products: {df['StockCode'].nunique():,}
Unique customers: {df['CustomerID'].nunique():,}

Date range:
Start: {df['Date'].min()}
End: {df['Date'].max()}

Daily dataset records: {len(daily_orders):,}
Daily product dataset records: {len(daily_product_orders):,}

Total unique daily invoices:
{daily_orders['NumberOfOrders'].sum():,}

Total revenue:
{df['TotalAmount'].sum():,.2f}

===============================================
DATA PREPROCESSING COMPLETED
"""

REPORT_PATH.write_text(report, encoding="utf-8")

print(report)

print("\nFILES GENERATED SUCCESSFULLY:")
print(CLEANED_PATH)
print(DAILY_PATH)
print(PRODUCT_DAILY_PATH)
print(REPORT_PATH)

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")
