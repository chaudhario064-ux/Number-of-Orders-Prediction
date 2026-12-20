import streamlit as st
import pandas as pd
import sys
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from batch_prediction import batch_predict
from prediction_history import save_prediction_records
st.set_page_config(
    page_title="Batch Prediction",
    page_icon="📁",
    layout="wide"
)
st.title("Batch Order Prediction")
st.caption(
    "Upload a CSV file containing future dates and generate multiple predictions."
)
st.divider()
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
uploaded_file = st.file_uploader(
    "Upload Input CSV",
    type=["csv"],
    help="CSV file must contain a Date column with future dates."
)
if uploaded_file is not None:
    try:
        input_data = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.dataframe(
            input_data.head(10),
            use_container_width=True,
            hide_index=True
        )
        st.write(f"Total uploaded records: {len(input_data)}")
        if st.button("Generate Batch Predictions", type="primary"):
            try:
                input_path = OUTPUT_DIR / "uploaded_batch_input.csv"
                output_path = OUTPUT_DIR / "batch_predictions.csv"
                input_data.to_csv(input_path, index=False)
                with st.spinner("Generating batch predictions..."):
                    result = batch_predict(
                        str(input_path),
                        str(output_path)
                    )
                if result is None or result.empty:
                    st.warning("No prediction results were generated.")
                else:
                    # Automatically save batch prediction history.
                    saved_records = save_prediction_records(
                        result,
                        "Batch"
                    )
                    st.success(
                        f"Batch predictions generated successfully! "
                        f"{saved_records} records saved to Prediction History."
                    )
                    col1, col2, col3 = st.columns(3)
                    col1.metric(
                        "Total Predicted Orders",
                        f"{result['PredictedOrders'].sum():,.0f}"
                    )
                    col2.metric(
                        "Average Orders",
                        f"{result['PredictedOrders'].mean():.2f}"
                    )
                    col3.metric(
                        "Total Predictions",
                        len(result)
                    )
                    st.divider()
                    st.subheader("Batch Prediction Results")
                    st.dataframe(
                        result,
                        use_container_width=True,
                        hide_index=True
                    )
                    csv_data = result.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Batch Predictions",
                        data=csv_data,
                        file_name="batch_predictions.csv",
                        mime="text/csv"
                    )
                    st.info(
                        "All batch predictions have been automatically "
                        "recorded in Prediction History."
                    )
            except Exception as error:
                st.error(f"Batch prediction failed: {error}")
    except Exception as error:
        st.error(f"Unable to read uploaded CSV: {error}")
st.divider()
st.caption(
    "Number of Orders Prediction | Batch Prediction Module"
)
