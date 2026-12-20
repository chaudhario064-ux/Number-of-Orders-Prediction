
import csv
from pathlib import Path
from openpyxl import load_workbook

BASE_DIR = Path(__file__).resolve().parent.parent

EXCEL_PATH = BASE_DIR / "dataset" / "raw" / "Online Retail.xlsx"
CSV_PATH = BASE_DIR / "dataset" / "raw" / "online_retail.csv"

print("=" * 60)
print("EXCEL TO CSV CONVERSION")
print("=" * 60)

if not EXCEL_PATH.exists():
    raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

print("\nOpening Excel in read-only mode...")

workbook = load_workbook(
    EXCEL_PATH,
    read_only=True,
    data_only=True
)

worksheet = workbook.active

print("Worksheet:", worksheet.title)
print("Starting conversion...")

total_rows = 0

try:
    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.writer(csv_file)

        for row in worksheet.iter_rows(values_only=True):
            writer.writerow([
                value.isoformat(sep=" ")
                if hasattr(value, "isoformat")
                else value
                for value in row
            ])

            total_rows += 1

            if total_rows % 50000 == 0:
                print(f"Processed {total_rows:,} rows...")

finally:
    workbook.close()

print("\nCONVERSION COMPLETED")
print("Total rows including header:", total_rows)
print("CSV file:", CSV_PATH)
print("CSV size:", round(CSV_PATH.stat().st_size / (1024 * 1024), 2), "MB")

print("=" * 60)
