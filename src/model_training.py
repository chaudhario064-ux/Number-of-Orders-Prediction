
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "orders_features.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading feature-engineered dataset...")

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

target = "NumberOfOrders"

# Only historical and calendar features.
# Exclude current-day transaction totals and target-derived columns.
excluded_columns = [
    "Date",
    target,
    "TotalQuantity",
    "TotalRevenue",
    "UniqueProducts",
    "UniqueCustomers",
    "AveragePrice"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
    and pd.api.types.is_numeric_dtype(df[col])
]

if len(df) < 60:
    raise ValueError(
        "Not enough feature rows for reliable chronological training."
    )

if not feature_columns:
    raise ValueError("No valid feature columns found.")

X = df[feature_columns].replace([np.inf, -np.inf], np.nan)
y = df[target]

# Chronological split: earlier dates for training, later dates for testing.
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Total rows:", len(df))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Number of features:", len(feature_columns))

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

results = []
trained_models = {}

print("\nStarting model training...\n")

for name, model in models.items():

    print("Training:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = model

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))
    print("-" * 40)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE")

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

joblib.dump(
    trained_models,
    MODEL_DIR / "all_models.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.joblib"
)

# Save actual and predicted values for later visualization.
best_predictions = np.maximum(
    best_model.predict(X_test), 0
)

prediction_results = pd.DataFrame({
    "Date": df["Date"].iloc[split_index:].values,
    "ActualOrders": y_test.values,
    "PredictedOrders": best_predictions
})

prediction_results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

with open(REPORT_DIR / "model_training_report.txt", "w") as file:
    file.write("NUMBER OF ORDERS PREDICTION - MODEL TRAINING REPORT\n")
    file.write("=" * 60 + "\n\n")
    file.write(f"Total records: {len(df)}\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n")
    file.write(f"Features used: {len(feature_columns)}\n")
    file.write(f"Best model: {best_model_name}\n\n")
    file.write(results_df.to_string(index=False))

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nBest model:", best_model_name)
print("Saved model:", MODEL_DIR / "best_model.joblib")
print("Model training completed successfully!")
