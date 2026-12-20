
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Reports Center",
    page_icon="📑",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[2]

st.title("Reports & Download Center")
st.caption(
    "Access project datasets, model results, evaluation reports "
    "and generated forecasting outputs."
)


# --------------------------------------------------
# DOWNLOAD HELPER
# --------------------------------------------------

def show_download_file(title, file_path, description):

    with st.container(border=True):

        col1, col2 = st.columns([3, 1])

        with col1:
            st.subheader(title)
            st.caption(description)

            if file_path.exists():
                st.success("Available")
            else:
                st.warning("File not available")

        with col2:
            if file_path.exists():

                try:
                    file_data = file_path.read_bytes()

                    st.download_button(
                        label="Download",
                        data=file_data,
                        file_name=file_path.name,
                        key=f"download_{file_path.as_posix()}",
                        use_container_width=True
                    )

                except OSError:
                    st.error("Unable to read file")


# --------------------------------------------------
# PROJECT SUMMARY
# --------------------------------------------------

st.header("Project Resources")

dataset_dir = BASE_DIR / "dataset" / "processed"
reports_dir = BASE_DIR / "reports"
outputs_dir = BASE_DIR / "outputs"

resource_paths = [
    dataset_dir / "cleaned_transactions.csv",
    dataset_dir / "daily_orders.csv",
    reports_dir / "model_comparison.csv",
    reports_dir / "evaluation" / "evaluation_metrics.csv",
    outputs_dir / "prediction_history.csv"
]

available_count = sum(path.exists() for path in resource_paths)

col1, col2 = st.columns(2)

with col1:
    st.metric("Available Key Files", available_count)

with col2:
    st.metric("Total Key Files", len(resource_paths))


# --------------------------------------------------
# 1. DATASET DOWNLOADS
# --------------------------------------------------

st.divider()
st.header("1. Dataset Downloads")

dataset_files = [
    (
        "Cleaned Transaction Dataset",
        dataset_dir / "cleaned_transactions.csv",
        "Cleaned transaction-level customer purchase data."
    ),
    (
        "Daily Orders Dataset",
        dataset_dir / "daily_orders.csv",
        "Daily aggregated order information."
    ),
    (
        "Daily Feature Dataset",
        dataset_dir / "orders_features.csv",
        "Engineered features used for daily order prediction."
    ),
    (
        "Weekly Feature Dataset",
        dataset_dir / "weekly_orders_features.csv",
        "Weekly aggregated forecasting features."
    ),
]

for title, path, description in dataset_files:
    show_download_file(title, path, description)


# --------------------------------------------------
# 2. MODEL RESULTS
# --------------------------------------------------

st.divider()
st.header("2. Model Results")

model_files = [
    (
        "Model Comparison",
        reports_dir / "model_comparison.csv",
        "Performance comparison of trained machine learning models."
    ),
    (
        "Test Predictions",
        reports_dir / "test_predictions.csv",
        "Actual and predicted values from model testing."
    ),
    (
        "Model Training Report",
        reports_dir / "model_training_report.txt",
        "Summary of model training and results."
    ),
]

for title, path, description in model_files:
    show_download_file(title, path, description)


# --------------------------------------------------
# 3. DATA PROCESSING REPORTS
# --------------------------------------------------

st.divider()
st.header("3. Data Processing Reports")

processing_files = [
    (
        "Data Cleaning Report",
        reports_dir / "data_cleaning_report.txt",
        "Summary of data cleaning operations."
    ),
    (
        "Feature Engineering Report",
        reports_dir / "feature_engineering_report.txt",
        "Summary of engineered features."
    ),
]

for title, path, description in processing_files:
    show_download_file(title, path, description)


# --------------------------------------------------
# 4. EDA REPORTS
# --------------------------------------------------

st.divider()
st.header("4. Exploratory Data Analysis Reports")

eda_dir = reports_dir / "eda"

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
                "Exploratory Data Analysis chart or report."
            )
    else:
        st.info("No EDA reports generated yet.")

else:
    st.info("EDA reports folder not found.")


# --------------------------------------------------
# 5. MODEL EVALUATION REPORTS
# --------------------------------------------------

st.divider()
st.header("5. Model Evaluation Reports")

evaluation_dir = reports_dir / "evaluation"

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
                "Model evaluation metric, chart or summary."
            )
    else:
        st.info("No evaluation reports generated yet.")

else:
    st.info("Evaluation reports folder not found.")


# --------------------------------------------------
# 6. FORECAST DOWNLOADS
# --------------------------------------------------

st.divider()
st.header("6. Forecast Downloads")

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
# 7. PREDICTION HISTORY
# --------------------------------------------------

st.divider()
st.header("7. Prediction History")

show_download_file(
    "Prediction History",
    outputs_dir / "prediction_history.csv",
    "Previously saved daily, batch and forecast prediction records."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Reports & Download Center"
)
