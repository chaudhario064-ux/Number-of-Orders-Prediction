from pathlib import Path
from datetime import datetime
import pandas as pd
# Project root
BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = BASE_DIR / "outputs" / "prediction_history.csv"
# Previous integrated page may have saved history here.
LEGACY_HISTORY_PATH = BASE_DIR / "src" / "outputs" / "prediction_history.csv"
COLUMNS = [
    "PredictionDate",
    "TargetDate",
    "PredictedOrders",
    "PredictionType"
]
def ensure_history_file():
    """Create the history file and migrate older records if available."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    if HISTORY_PATH.exists():
        frames.append(pd.read_csv(HISTORY_PATH))
    if LEGACY_HISTORY_PATH.exists():
        frames.append(pd.read_csv(LEGACY_HISTORY_PATH))
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        for column in COLUMNS:
            if column not in combined.columns:
                combined[column] = None
        combined = combined[COLUMNS]
        combined = combined.drop_duplicates(
            subset=["TargetDate", "PredictionType"],
            keep="last"
        )
        combined.to_csv(HISTORY_PATH, index=False)
    elif not HISTORY_PATH.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(
            HISTORY_PATH,
            index=False
        )
def load_prediction_history():
    """Load all saved prediction records."""
    ensure_history_file()
    return pd.read_csv(HISTORY_PATH)
def save_prediction_records(predictions, prediction_type):
    """
    Save one or multiple predictions.
    Supported input columns:
    Date or TargetDate
    PredictedOrders
    Existing records with the same date and prediction type
    are updated instead of duplicated.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("Predictions must be a pandas DataFrame.")
    if predictions.empty:
        raise ValueError("No prediction records were provided.")
    data = predictions.copy()
    if "Date" in data.columns:
        date_column = "Date"
    elif "TargetDate" in data.columns:
        date_column = "TargetDate"
    else:
        raise ValueError(
            "Prediction data must contain Date or TargetDate."
        )
    if "PredictedOrders" not in data.columns:
        raise ValueError(
            "Prediction data must contain PredictedOrders."
        )
    dates = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )
    values = pd.to_numeric(
        data["PredictedOrders"],
        errors="coerce"
    )
    if dates.isna().any():
        raise ValueError("Invalid prediction date found.")
    if values.isna().any():
        raise ValueError("Invalid predicted order value found.")
    if not values.map(lambda value: pd.notna(value) and value >= 0).all():
        raise ValueError("Predicted orders cannot be negative.")
    new_records = pd.DataFrame({
        "PredictionDate": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "TargetDate": dates.dt.strftime("%Y-%m-%d"),
        "PredictedOrders": values.round().astype(int),
        "PredictionType": prediction_type
    })
    ensure_history_file()
    existing = pd.read_csv(HISTORY_PATH)
    updated = pd.concat(
        [existing, new_records],
        ignore_index=True
    )
    updated = updated[COLUMNS]
    # Prevent duplicate records for the same date and type.
    updated = updated.drop_duplicates(
        subset=["TargetDate", "PredictionType"],
        keep="last"
    )
    updated["_SortDate"] = pd.to_datetime(
        updated["TargetDate"],
        errors="coerce"
    )
    updated = updated.sort_values(
        "_SortDate"
    ).drop(columns=["_SortDate"])
    temp_path = HISTORY_PATH.with_suffix(".tmp")
    updated.to_csv(temp_path, index=False)
    temp_path.replace(HISTORY_PATH)
    return len(new_records)
def clear_prediction_history():
    """Delete all saved prediction records."""
    ensure_history_file()
    pd.DataFrame(columns=COLUMNS).to_csv(
        HISTORY_PATH,
        index=False
    )
