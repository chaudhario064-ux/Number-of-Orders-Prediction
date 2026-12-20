
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.joblib"

print("Loading trained model...")

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

history = pd.read_csv(DATA_PATH, parse_dates=["Date"])
history = history.sort_values("Date").reset_index(drop=True)


def create_prediction_features(history, target_date):

    target_date = pd.Timestamp(target_date)

    if target_date <= history["Date"].max():
        raise ValueError(
            "Prediction date must be later than the latest historical date."
        )

    orders = history["NumberOfOrders"].astype(float)

    features = {}

    features["Year"] = target_date.year
    features["Month"] = target_date.month
    features["Day"] = target_date.day
    features["DayOfWeek"] = target_date.dayofweek
    features["DayOfYear"] = target_date.dayofyear
    features["Quarter"] = target_date.quarter
    features["WeekOfYear"] = int(target_date.isocalendar().week)
    features["IsWeekend"] = int(target_date.dayofweek >= 5)
    features["IsMonthStart"] = int(target_date.is_month_start)
    features["IsMonthEnd"] = int(target_date.is_month_end)

    features["Month_Sin"] = np.sin(
        2 * np.pi * target_date.month / 12
    )
    features["Month_Cos"] = np.cos(
        2 * np.pi * target_date.month / 12
    )
    features["DayOfWeek_Sin"] = np.sin(
        2 * np.pi * target_date.dayofweek / 7
    )
    features["DayOfWeek_Cos"] = np.cos(
        2 * np.pi * target_date.dayofweek / 7
    )

    # UK holiday calendar, matching feature engineering.
    import holidays

    uk_holidays = holidays.UK(years=[target_date.year])
    features["IsHoliday"] = int(target_date.date() in uk_holidays)

    for lag in [1, 2, 3, 7, 14, 30]:
        features[f"Orders_Lag_{lag}"] = (
            orders.iloc[-lag] if len(orders) >= lag else np.nan
        )

    for column in ["TotalQuantity", "TotalRevenue", "AveragePrice"]:
        if column in history.columns:
            values = history[column].astype(float)

            for lag in [1, 7]:
                features[f"{column}_Lag_{lag}"] = (
                    values.iloc[-lag] if len(values) >= lag else np.nan
                )

    for window in [7, 14, 30]:
        features[f"Orders_Rolling_Mean_{window}"] = (
            orders.tail(window).mean()
        )

    for window in [7, 30]:
        features[f"Orders_Rolling_Std_{window}"] = (
            orders.tail(window).std()
        )

    input_data = pd.DataFrame([features])

    # Ensure exactly the same feature order used during training.
    input_data = input_data.reindex(columns=feature_columns)

    input_data = input_data.replace(
        [np.inf, -np.inf], np.nan
    )

    return input_data


def predict_orders(target_date):

    input_data = create_prediction_features(
        history,
        target_date
    )

    prediction = model.predict(input_data)[0]

    return max(0, round(float(prediction)))


if __name__ == "__main__":

    print("\nDAILY ORDER PREDICTION")
    print("=" * 40)

    print("Latest historical date:", history["Date"].max().date())

    date_input = input(
        "\nEnter future date (YYYY-MM-DD): "
    )

    try:
        predicted_orders = predict_orders(date_input)

        print("\nPrediction completed!")
        print("Date:", date_input)
        print("Predicted Number of Orders:", predicted_orders)

    except Exception as error:
        print("\nPrediction failed:", error)
