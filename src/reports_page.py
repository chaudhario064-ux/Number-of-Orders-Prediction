
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Reports Center",
    page_icon="📑",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

st.title("📑 Reports & Download Center")
st.caption("Download project datasets, model results and generated reports.")


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def show_download_file(title, file_path, description):

    st.write(f"**{title}**")
    st.caption(description)

    if file_path.exists():

        with open(file_path, "rb") as file:
            file_data = file.read()

        st.download_button(
            label=f"Download {file_path.name}",
            data=file_data,
            file_name=file_path.name,
            key=str(file_path),
        )

        st.success("File available")

    else:
        st.warning(f"File not found: {file_path.relative_to(BASE_DIR)}")

    st.divider()


# --------------------------------------------------
# PROJECT DATASETS
# --------------------------------------------------

st.header("1. Dataset Downloads")

show_download_file(
    "Cleaned Transaction Dataset",
    BASE_DIR / "dataset" / "processed" / "cleaned_transactions.csv",
    "Processed transaction-level customer purchase data."
)

show_download_file(
    "Daily Orders Dataset",
    BASE_DIR / "dataset" / "processed" / "daily_orders.csv",
    "Daily aggregated order information."
)

show_download_file(
    "Daily Feature Dataset",
    BASE_DIR / "dataset" / "processed" / "orders_features.csv",
    "Engineered features used for daily order prediction."
)

show_download_file(
    "Weekly Feature Dataset",
    BASE_DIR / "dataset" / "processed" / "weekly_orders_features.csv",
    "Weekly aggregated forecasting features."
)


# --------------------------------------------------
# MODEL RESULTS
# --------------------------------------------------

st.header("2. Model Results")

show_download_file(
    "Model Comparison",
    BASE_DIR / "reports" / "model_comparison.csv",
    "MAE, RMSE and R2 results of trained models."
)

show_download_file(
    "Test Predictions",
    BASE_DIR / "reports" / "test_predictions.csv",
    "Actual and predicted values from model testing."
)

show_download_file(
    "Model Training Report",
    BASE_DIR / "reports" / "model_training_report.txt",
    "Summary of model training and evaluation."
)

show_download_file(
    "Data Cleaning Report",
    BASE_DIR / "reports" / "data_cleaning_report.txt",
    "Summary of data cleaning operations."
)

show_download_file(
    "Feature Engineering Report",
    BASE_DIR / "reports" / "feature_engineering_report.txt",
    "Summary of engineered features."
)


# --------------------------------------------------
# EDA REPORTS
# --------------------------------------------------

st.header("3. Exploratory Data Analysis Reports")

eda_dir = BASE_DIR / "reports" / "eda"

if eda_dir.exists():

    eda_files = sorted(
        file for file in eda_dir.iterdir()
        if file.is_file()
    )

    if eda_files:

        for file_path in eda_files:
            show_download_file(
                file_path.stem.replace("_", " ").title(),
                file_path,
                "Exploratory Data Analysis output."
            )

    else:
        st.info("No EDA reports generated yet.")

else:
    st.info("EDA reports folder not found.")


# --------------------------------------------------
# EVALUATION REPORTS
# --------------------------------------------------

st.header("4. Model Evaluation Reports")

evaluation_dir = BASE_DIR / "reports" / "evaluation"

if evaluation_dir.exists():

    evaluation_files = sorted(
        file for file in evaluation_dir.iterdir()
        if file.is_file()
    )

    if evaluation_files:

        for file_path in evaluation_files:
            show_download_file(
                file_path.stem.replace("_", " ").title(),
                file_path,
                "Model evaluation chart or summary."
            )

    else:
        st.info("No evaluation reports generated yet.")

else:
    st.info("Evaluation reports folder not found.")


# --------------------------------------------------
# FORECAST REPORTS
# --------------------------------------------------

st.header("5. Forecast Downloads")

outputs_dir = BASE_DIR / "outputs"

if outputs_dir.exists():

    forecast_files = sorted(
        outputs_dir.glob("forecast_*_days.csv")
    )

    if forecast_files:

        for file_path in forecast_files:
            show_download_file(
                file_path.stem.replace("_", " ").title(),
                file_path,
                "Generated future order forecast."
            )

    else:
        st.info("No forecast CSV files found.")

else:
    st.info("Outputs folder not found.")


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.header("6. Prediction History")

show_download_file(
    "Prediction History",
    BASE_DIR / "outputs" / "prediction_history.csv",
    "Previously saved prediction records."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Reports & Download Center"
)
