
import pandas as pd
import numpy as np
import joblib
import holidays

from pathlib import Path


# -------------------- PROJECT PATHS --------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "daily_orders.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.joblib"


# -------------------- LOAD MODEL AND DATA --------------------

model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

history = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

history = history.sort_values("Date").reset_index(drop=True)


# -------------------- FEATURE ENGINEERING --------------------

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

        "Month_Sin": np.sin(
            2 * np.pi * target_date.month / 12
        ),

        "Month_Cos": np.cos(
            2 * np.pi * target_date.month / 12
        ),

        "DayOfWeek_Sin": np.sin(
            2 * np.pi * target_date.dayofweek / 7
        ),

        "DayOfWeek_Cos": np.cos(
            2 * np.pi * target_date.dayofweek / 7
        )
    }

    uk_holidays = holidays.UK(years=[target_date.year])

    features["IsHoliday"] = int(
        target_date.date() in uk_holidays
    )

    # Order lag features
    for lag in [1, 2, 3, 7, 14, 30]:

        features[f"Orders_Lag_{lag}"] = (
            orders.iloc[-lag]
            if len(orders) >= lag
            else np.nan
        )

    # Historical transaction lag features
    for column in [
        "TotalQuantity",
        "TotalRevenue",
        "AveragePrice"
    ]:

        if column in data.columns:

            values = data[column].astype(float)

            for lag in [1, 7]:

                features[f"{column}_Lag_{lag}"] = (
                    values.iloc[-lag]
                    if len(values) >= lag
                    else np.nan
                )

    # Rolling order averages
    for window in [7, 14, 30]:

        features[f"Orders_Rolling_Mean_{window}"] = (
            orders.tail(window).mean()
        )

    # Rolling standard deviation
    for window in [7, 30]:

        features[f"Orders_Rolling_Std_{window}"] = (
            orders.tail(window).std()
        )

    input_df = pd.DataFrame([features])

    input_df = input_df.reindex(
        columns=feature_columns
    )

    return input_df.replace(
        [np.inf, -np.inf],
        np.nan
    )


# -------------------- BATCH PREDICTION --------------------

def batch_predict(input_file, output_file):

    input_file = Path(input_file)
    output_file = Path(output_file)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    # Read input CSV
    input_df = pd.read_csv(input_file)

    if "Date" not in input_df.columns:
        raise ValueError(
            "Input CSV must contain a Date column."
        )

    if input_df.empty:
        raise ValueError(
            "Input CSV is empty."
        )

    # Convert dates
    input_df["Date"] = pd.to_datetime(
        input_df["Date"],
        errors="coerce"
    )

    if input_df["Date"].isna().any():
        raise ValueError(
            "Some dates are invalid. Please check the Date column."
        )

    input_df["Date"] = input_df["Date"].dt.normalize()

    # Check duplicate dates
    if input_df["Date"].duplicated().any():
        raise ValueError(
            "Duplicate dates found in input CSV."
        )

    # Sort dates
    input_df = input_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    requested_dates = input_df["Date"].tolist()

    # Latest historical date
    last_historical_date = history["Date"].max().normalize()

    # Validate future dates
    if any(
        date <= last_historical_date
        for date in requested_dates
    ):
        raise ValueError(
            "All prediction dates must be after "
            f"{last_historical_date.date()}."
        )

    # Create independent forecasting history
    forecast_history = history.copy()

    forecast_results = []

    first_date = last_historical_date + pd.Timedelta(days=1)

    final_date = max(requested_dates)

    requested_date_set = set(requested_dates)

    # Recursive daily prediction
    for forecast_date in pd.date_range(
        start=first_date,
        end=final_date,
        freq="D"
    ):

        X = build_features(
            forecast_history,
            forecast_date
        )

        predicted_orders = model.predict(X)[0]

        predicted_orders = max(
            0,
            round(float(predicted_orders))
        )

        # Save only requested dates
        if forecast_date in requested_date_set:

            forecast_results.append({
                "Date": forecast_date,
                "PredictedOrders": predicted_orders
            })

        # Append predicted day for next prediction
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
            [
                forecast_history,
                pd.DataFrame([new_row])
            ],
            ignore_index=True
        )

    # Final results
    result = pd.DataFrame(forecast_results)

    if result.empty:
        raise ValueError(
            "No predictions were generated."
        )

    result["Date"] = pd.to_datetime(
        result["Date"]
    ).dt.strftime("%Y-%m-%d")

    # Save output CSV
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        output_file,
        index=False
    )

    return result


# -------------------- COMMAND LINE EXECUTION --------------------

if __name__ == "__main__":

    print("=" * 55)
    print("NUMBER OF ORDERS - BATCH PREDICTION")
    print("=" * 55)

    print(
        "\nLatest historical date:",
        history["Date"].max().date()
    )

    try:

        input_path = input(
            "\nEnter input CSV path: "
        ).strip()

        output_path = input(
            "Enter output CSV path: "
        ).strip()

        result = batch_predict(
            input_path,
            output_path
        )

        print("\nBATCH PREDICTION RESULTS")
        print("=" * 55)

        print(
            result.to_string(index=False)
        )

        print("\nTotal predicted orders:",
              result["PredictedOrders"].sum())

        print("Average daily orders:",
              round(result["PredictedOrders"].mean(), 2))

        print("Prediction dates:",
              len(result))

        print("\nOutput saved successfully:")
        print(output_path)

    except Exception as error:

        print("\nBatch prediction failed:")
        print(error)
