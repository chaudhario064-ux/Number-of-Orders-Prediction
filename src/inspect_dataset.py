
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "online_retail.csv"

print("=" * 60)
print("NUMBER OF ORDERS PREDICTION")
print("DATASET INSPECTION")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError("CSV dataset not found. Run conversion first.")

print("\nLoading CSV dataset...")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print("\n1. DATASET LOADED SUCCESSFULLY")
print("Shape:", df.shape)

print("\n2. FIRST FIVE RECORDS")
print(df.head().to_string())

print("\n3. COLUMN NAMES")
print(df.columns.tolist())

print("\n4. DATA TYPES")
print(df.dtypes)

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

print("\n7. NUMERICAL STATISTICS")
print(df.describe().to_string())

print("\n8. DATE RANGE")

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

print("Start:", df["InvoiceDate"].min())
print("End:", df["InvoiceDate"].max())

print("\n9. UNIQUE PRODUCTS")
print(df["StockCode"].nunique())

print("\n10. UNIQUE CUSTOMERS")
print(df["CustomerID"].nunique())

print("\n11. UNIQUE COUNTRIES")
print(df["Country"].nunique())

print("\n12. CANCELLATION RECORDS")

cancelled = (
    df["InvoiceNo"]
    .astype(str)
    .str.startswith("C", na=False)
)

print(cancelled.sum())

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)
