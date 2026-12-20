
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Model Performance | Order Prediction",
    page_icon="📊",
    layout="wide"
)

# Correct project root path
BASE_DIR = Path(__file__).resolve().parents[2]

COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
PREDICTIONS_PATH = BASE_DIR / "reports" / "test_predictions.csv"
EVALUATION_PATH = BASE_DIR / "reports" / "evaluation" / "evaluation_metrics.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🤖 Model Performance Dashboard")

st.caption(
    "Compare machine learning models and evaluate prediction accuracy."
)

st.divider()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_csv(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception as error:
        st.error(f"Unable to read {path.name}: {error}")
        return pd.DataFrame()


def find_column(dataframe, candidates):

    lookup = {
        str(column).strip().lower().replace(" ", "").replace("_", ""): column
        for column in dataframe.columns
    }

    for candidate in candidates:

        key = candidate.lower().replace(" ", "").replace("_", "")

        if key in lookup:
            return lookup[key]

    return None


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

comparison_df = load_csv(COMPARISON_PATH)

predictions_df = load_csv(PREDICTIONS_PATH)

evaluation_df = load_csv(EVALUATION_PATH)


# --------------------------------------------------
# FILE VALIDATION
# --------------------------------------------------

if comparison_df.empty and evaluation_df.empty:

    st.error("Model evaluation reports are not available.")

    st.write("Expected report location:")

    st.code(str(BASE_DIR / "reports"))

    st.stop()


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

st.header("1. Model Comparison")

if not comparison_df.empty:

    comparison_df.columns = (
        comparison_df.columns.astype(str).str.strip()
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    model_column = find_column(
        comparison_df,
        ["Model", "Model Name", "Algorithm", "Estimator"]
    )

    if model_column is None:
        model_column = comparison_df.columns[0]

    metric_candidates = {

        "MAE": ["MAE", "Mean Absolute Error"],

        "RMSE": ["RMSE", "Root Mean Squared Error"],

        "R²": ["R2", "R²", "R2 Score", "R Squared"],

        "MAPE": ["MAPE", "Mean Absolute Percentage Error"]

    }

    detected_metrics = {}

    for metric_name, candidates in metric_candidates.items():

        column = find_column(comparison_df, candidates)

        if column is not None:

            comparison_df[column] = pd.to_numeric(
                comparison_df[column],
                errors="coerce"
            )

            detected_metrics[metric_name] = column

    if detected_metrics:

        st.subheader("Model Performance Charts")

        chart_columns = st.columns(2)

        for index, (metric_name, metric_column) in enumerate(
            detected_metrics.items()
        ):

            chart_df = comparison_df[
                [model_column, metric_column]
            ].dropna().copy()

            if chart_df.empty:
                continue

            fig = px.bar(
                chart_df,
                x=model_column,
                y=metric_column,
                color=model_column,
                text_auto=".3f",
                title=f"{metric_name} Comparison"
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Machine Learning Model",
                yaxis_title=metric_name
            )

            with chart_columns[index % 2]:

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # Best model according to RMSE

        if "RMSE" in detected_metrics:

            rmse_column = detected_metrics["RMSE"]

            valid_models = comparison_df.dropna(
                subset=[rmse_column]
            )

            if not valid_models.empty:

                best_row = valid_models.loc[
                    valid_models[rmse_column].idxmin()
                ]

                st.subheader("Best Performing Model")

                st.metric(
                    "Model with Lowest RMSE",
                    str(best_row[model_column]),
                    f"RMSE: {best_row[rmse_column]:.4f}"
                )

    else:

        st.warning(
            "Metric columns could not be identified in model_comparison.csv."
        )

else:

    st.warning("Model comparison CSV is unavailable.")


st.divider()


# --------------------------------------------------
# FINAL MODEL EVALUATION
# --------------------------------------------------

st.header("2. Final Model Evaluation")

if not evaluation_df.empty:

    st.dataframe(
        evaluation_df,
        use_container_width=True,
        hide_index=True
    )

    if len(evaluation_df.columns) >= 2:

        name_column = evaluation_df.columns[0]

        value_column = evaluation_df.columns[1]

        metric_lookup = {}

        for _, row in evaluation_df.iterrows():

            name = str(row[name_column]).strip().upper()

            value = pd.to_numeric(
                pd.Series([row[value_column]]),
                errors="coerce"
            ).iloc[0]

            if pd.notna(value):
                metric_lookup[name] = value

        aliases = {

            "MAE": ["MAE", "MEAN ABSOLUTE ERROR"],

            "RMSE": ["RMSE", "ROOT MEAN SQUARED ERROR"],

            "R²": ["R2", "R²", "R2 SCORE", "R SQUARED"],

            "MAPE": [
                "MAPE",
                "MEAN ABSOLUTE PERCENTAGE ERROR"
            ]

        }

        metric_values = {}

        for display_name, possible_names in aliases.items():

            for possible_name in possible_names:

                if possible_name in metric_lookup:

                    metric_values[display_name] = (
                        metric_lookup[possible_name]
                    )

                    break

        if metric_values:

            metric_cols = st.columns(len(metric_values))

            for index, (name, value) in enumerate(
                metric_values.items()
            ):

                metric_cols[index].metric(
                    name,
                    f"{value:.4f}"
                )

else:

    st.info("Detailed evaluation metrics are unavailable.")


st.divider()


# --------------------------------------------------
# ACTUAL VS PREDICTED
# --------------------------------------------------

st.header("3. Actual vs Predicted Orders")

if not predictions_df.empty:

    predictions_df.columns = (
        predictions_df.columns.astype(str).str.strip()
    )

    actual_column = find_column(
        predictions_df,
        [
            "Actual",
            "ActualOrders",
            "y_test",
            "True",
            "Actual Value"
        ]
    )

    predicted_column = find_column(
        predictions_df,
        [
            "Predicted",
            "PredictedOrders",
            "Prediction",
            "Predicted Value"
        ]
    )

    if actual_column and predicted_column:

        plot_df = predictions_df.copy()

        plot_df[actual_column] = pd.to_numeric(
            plot_df[actual_column],
            errors="coerce"
        )

        plot_df[predicted_column] = pd.to_numeric(
            plot_df[predicted_column],
            errors="coerce"
        )

        plot_df = plot_df.dropna(
            subset=[actual_column, predicted_column]
        ).reset_index(drop=True)

        if not plot_df.empty:

            plot_df["Test Record"] = range(
                1,
                len(plot_df) + 1
            )

            line_df = plot_df.melt(
                id_vars=["Test Record"],
                value_vars=[
                    actual_column,
                    predicted_column
                ],
                var_name="Series",
                value_name="Orders"
            )

            fig_line = px.line(
                line_df,
                x="Test Record",
                y="Orders",
                color="Series",
                title="Actual Orders vs Predicted Orders"
            )

            st.plotly_chart(
                fig_line,
                use_container_width=True
            )

            col1, col2 = st.columns(2)

            with col1:

                fig_scatter = px.scatter(
                    plot_df,
                    x=actual_column,
                    y=predicted_column,
                    title="Actual vs Predicted Scatter Plot",
                    labels={
                        actual_column: "Actual Orders",
                        predicted_column: "Predicted Orders"
                    }
                )

                st.plotly_chart(
                    fig_scatter,
                    use_container_width=True
                )

            with col2:

                plot_df["Prediction Error"] = (
                    plot_df[actual_column]
                    - plot_df[predicted_column]
                )

                fig_error = px.histogram(
                    plot_df,
                    x="Prediction Error",
                    nbins=25,
                    title="Prediction Error Distribution"
                )

                st.plotly_chart(
                    fig_error,
                    use_container_width=True
                )

            st.caption(
                f"Evaluation records displayed: {len(plot_df)}"
            )

        else:

            st.warning("No valid prediction records found.")

    else:

        st.warning(
            "Actual and Predicted columns were not identified. "
            "Please check test_predictions.csv."
        )

else:

    st.warning("Test predictions CSV is unavailable.")


st.divider()


# --------------------------------------------------
# TRAINED MODEL ARTIFACT
# --------------------------------------------------

st.header("4. Trained Model")

if MODEL_PATH.exists():

    try:

        joblib.load(MODEL_PATH)

        st.success(
            "Best trained model artifact is available and readable."
        )

    except Exception as error:

        st.warning(
            f"Model artifact could not be loaded: {error}"
        )

else:

    st.warning("Best model artifact was not found.")


st.divider()


# --------------------------------------------------
# DOWNLOAD REPORTS
# --------------------------------------------------

st.header("5. Download Evaluation Reports")

download_col1, download_col2, download_col3 = st.columns(3)

with download_col1:

    if COMPARISON_PATH.exists():

        st.download_button(
            "Download Model Comparison",
            data=COMPARISON_PATH.read_bytes(),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

with download_col2:

    if PREDICTIONS_PATH.exists():

        st.download_button(
            "Download Test Predictions",
            data=PREDICTIONS_PATH.read_bytes(),
            file_name="test_predictions.csv",
            mime="text/csv"
        )

with download_col3:

    if EVALUATION_PATH.exists():

        st.download_button(
            "Download Evaluation Metrics",
            data=EVALUATION_PATH.read_bytes(),
            file_name="evaluation_metrics.csv",
            mime="text/csv"
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Model Performance Evaluation"
)
