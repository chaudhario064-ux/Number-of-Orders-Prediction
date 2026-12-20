from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
EVALUATION_DIR = REPORTS_DIR / "evaluation"
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
INPUT_FILE = REPORTS_DIR / "test_predictions.csv"
print("=" * 60)
print("NUMBER OF ORDERS PREDICTION")
print("MODEL EVALUATION")
print("=" * 60)
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Test predictions file not found: {INPUT_FILE}"
    )
data = pd.read_csv(INPUT_FILE)
required_columns = [
    "Date",
    "ActualOrders",
    "PredictedOrders"
]
for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Missing required column: {column}")
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["ActualOrders"] = pd.to_numeric(
    data["ActualOrders"], errors="coerce"
)
data["PredictedOrders"] = pd.to_numeric(
    data["PredictedOrders"], errors="coerce"
)
data = data.dropna(subset=required_columns).copy()
if data.empty:
    raise ValueError("No valid test prediction records found.")
actual = data["ActualOrders"].to_numpy()
predicted = data["PredictedOrders"].to_numpy()
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)
mape = np.mean(
    np.abs((actual - predicted) / np.maximum(np.abs(actual), 1))
) * 100
data["PredictionError"] = actual - predicted
data["AbsoluteError"] = np.abs(data["PredictionError"])
metrics = {
    "Metric": [
        "Mean Absolute Error (MAE)",
        "Root Mean Squared Error (RMSE)",
        "R2 Score",
        "Mean Absolute Percentage Error (MAPE)"
    ],
    "Value": [
        mae,
        rmse,
        r2,
        mape
    ]
}
metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(
    EVALUATION_DIR / "evaluation_metrics.csv",
    index=False
)
data.to_csv(
    EVALUATION_DIR / "detailed_predictions.csv",
    index=False
)
# 1. Actual vs Predicted Orders
plt.figure(figsize=(12, 6))
plt.plot(
    data["Date"], actual,
    label="Actual Orders",
    marker="o",
    linewidth=2
)
plt.plot(
    data["Date"], predicted,
    label="Predicted Orders",
    marker="o",
    linewidth=2
)
plt.title("Actual vs Predicted Orders")
plt.xlabel("Date")
plt.ylabel("Number of Orders")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    EVALUATION_DIR / "actual_vs_predicted.png",
    dpi=300
)
plt.close()
# 2. Actual vs Predicted Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(actual, predicted, alpha=0.7)
minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())
plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)
plt.title("Actual vs Predicted Scatter Plot")
plt.xlabel("Actual Orders")
plt.ylabel("Predicted Orders")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    EVALUATION_DIR / "prediction_scatter.png",
    dpi=300
)
plt.close()
# 3. Prediction Error Distribution
plt.figure(figsize=(8, 6))
plt.hist(
    data["PredictionError"],
    bins=20,
    edgecolor="black"
)
plt.title("Prediction Error Distribution")
plt.xlabel("Actual Orders - Predicted Orders")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    EVALUATION_DIR / "error_distribution.png",
    dpi=300
)
plt.close()
# 4. Absolute Error Over Time
plt.figure(figsize=(12, 5))
plt.plot(
    data["Date"],
    data["AbsoluteError"],
    marker="o"
)
plt.title("Absolute Prediction Error Over Time")
plt.xlabel("Date")
plt.ylabel("Absolute Error")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    EVALUATION_DIR / "absolute_error.png",
    dpi=300
)
plt.close()
# Save evaluation report
report = f"""
NUMBER OF ORDERS PREDICTION
MODEL EVALUATION REPORT
========================================
Evaluation Dataset:
{INPUT_FILE.name}
Total Test Records: {len(data)}
Evaluation Start Date: {data['Date'].min().date()}
Evaluation End Date: {data['Date'].max().date()}
PERFORMANCE METRICS
----------------------------------------
Mean Absolute Error (MAE): {mae:.4f}
Root Mean Squared Error (RMSE): {rmse:.4f}
R2 Score: {r2:.4f}
Mean Absolute Percentage Error (MAPE): {mape:.2f}%
ERROR ANALYSIS
----------------------------------------
Mean Actual Orders: {actual.mean():.2f}
Mean Predicted Orders: {predicted.mean():.2f}
Maximum Absolute Error: {data['AbsoluteError'].max():.2f}
Minimum Absolute Error: {data['AbsoluteError'].min():.2f}
OUTPUT FILES
----------------------------------------
evaluation_metrics.csv
detailed_predictions.csv
actual_vs_predicted.png
prediction_scatter.png
error_distribution.png
absolute_error.png
Note:
Metrics are calculated from the existing chronological
test predictions. No model retraining was performed.
"""
with open(
    EVALUATION_DIR / "evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)
print("\nMODEL EVALUATION COMPLETED")
print("=" * 60)
print(metrics_df.to_string(index=False))
print("\nEvaluation records:", len(data))
print("\nGenerated files:")
for file in EVALUATION_DIR.iterdir():
    print("-", file.name)
print("\nEvaluation report saved successfully.")
