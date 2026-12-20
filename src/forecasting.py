
import pandas as pd
import numpy as np
import joblib
import holidays

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.joblib"

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

history = pd.read_csv(DATA_PATH, parse_dates=["Date"])
history = history.sort_values("Date").reset_index(drop=True)


def build_features(data, target_date):

    target_date = pd.Timestamp(target_date)

    orders = data["NumberOfOrders"].astype(float)

    features = {
        "Year": target_date.year,
        "Month": target_date.month,
        "Day": target_date.day,
        "DayOfWeek": target_date.dayofweek,
        "DayOfYear": target_date.dayofyear,
        "Quarter": target_date.quarter,
        "WeekOfYear": int(target_date.isocalendar().week),
        "IsWeekend": int(target_date.dayofweek >= 5),
        "IsMonthStart": int(target_date.is_month_start),
        "IsMonthEnd": int(target_date.is_month_end),
        "Month_Sin": np.sin(2 * np.pi * target_date.month / 12),
        "Month_Cos": np.cos(2 * np.pi * target_date.month / 12),
        "DayOfWeek_Sin": np.sin(2 * np.pi * target_date.dayofweek / 7),
        "DayOfWeek_Cos": np.cos(2 * np.pi * target_date.dayofweek / 7),
    }

    uk_holidays = holidays.UK(years=[target_date.year])
    features["IsHoliday"] = int(target_date.date() in uk_holidays)

    for lag in [1, 2, 3, 7, 14, 30]:
        features[f"Orders_Lag_{lag}"] = (
            orders.iloc[-lag] if len(orders) >= lag else np.nan
        )

    # These historical transaction values are only used as lagged features.
    for column in ["TotalQuantity", "TotalRevenue", "AveragePrice"]:
        if column in data.columns:
            values = data[column].astype(float)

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

    input_df = pd.DataFrame([features])
    input_df = input_df.reindex(columns=feature_columns)

    return input_df.replace([np.inf, -np.inf], np.nan)


def forecast_orders(days=7):

    if days < 1:
        raise ValueError("Forecast days must be at least 1.")

    forecast_history = history.copy()

    last_date = forecast_history["Date"].max()
    forecast_results = []

    for step in range(1, days + 1):

        forecast_date = last_date + pd.Timedelta(days=step)

        X = build_features(
            forecast_history,
            forecast_date
        )

        predicted_orders = model.predict(X)[0]
        predicted_orders = max(0, round(float(predicted_orders)))

        forecast_results.append({
            "Date": forecast_date,
            "PredictedOrders": predicted_orders
        })

        # Append predicted day for recursive forecasting.
        new_row = {
            "Date": forecast_date,
            "NumberOfOrders": predicted_orders,
            "TotalQuantity": np.nan,
            "TotalRevenue": np.nan,
            "UniqueProducts": np.nan,
            "UniqueCustomers": np.nan,
            "AveragePrice": np.nan
        }

        forecast_history = pd.concat(
            [forecast_history, pd.DataFrame([new_row])],
            ignore_index=True
        )

    return pd.DataFrame(forecast_results)


if __name__ == "__main__":

    print("NUMBER OF ORDERS FORECASTING")
    print("=" * 45)

    print("Latest historical date:", history["Date"].max().date())

    try:
        days = int(input("Enter forecast days (7 / 14 / 30): "))

        if days not in [7, 14, 30]:
            raise ValueError("Please enter 7, 14, or 30.")

        forecast = forecast_orders(days)

        output_dir = BASE_DIR / "outputs"
        output_dir.mkdir(exist_ok=True)

        output_path = output_dir / f"forecast_{days}_days.csv"

        forecast.to_csv(output_path, index=False)

        print("\nFORECAST RESULTS")
        print(forecast.to_string(index=False))

        print("\nTotal predicted orders:", forecast["PredictedOrders"].sum())
        print("Average daily orders:", round(forecast["PredictedOrders"].mean(), 2))
        print("Saved:", output_path)

    except Exception as error:
        print("\nForecast failed:", error)
