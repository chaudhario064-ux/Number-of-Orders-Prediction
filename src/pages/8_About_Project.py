
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="About | Number of Orders Prediction",
    page_icon="ℹ️",
    layout="wide"
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("About Number of Orders Prediction")

st.caption(
    "Project overview, objectives, dataset information, "
    "technologies and machine learning methodology."
)

st.divider()


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

st.header("Project Overview")

st.markdown("""
The **Number of Orders Prediction System** is a machine
learning-based application developed to forecast future
customer orders using historical retail transaction data.

The system analyzes historical purchasing patterns,
identifies trends and generates daily and multi-day
order forecasts.

The main purpose is to support businesses in inventory
planning, demand forecasting and operational
decision-making.
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Original Records", "541,909")

with col2:
    st.metric("Dataset Columns", "8")

with col3:
    st.metric("Best Model", "Random Forest")


st.divider()


# --------------------------------------------------
# PROJECT OBJECTIVES
# --------------------------------------------------

st.header("Project Objectives")

objectives = [
    "Analyze historical customer transaction data.",
    "Clean and preprocess retail transaction records.",
    "Perform Exploratory Data Analysis (EDA).",
    "Create date-based and lag-based predictive features.",
    "Train and compare multiple machine learning models.",
    "Predict future daily customer orders.",
    "Generate multi-day forecasting outputs.",
    "Develop an interactive analytics dashboard."
]

for objective in objectives:
    st.markdown(f"- {objective}")


st.divider()


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

st.header("Dataset Information")

st.markdown("**Dataset Name:** Online Retail Dataset")

st.markdown(
    "**Source:** UCI Machine Learning Repository"
)

st.markdown(
    "**Period:** December 2010 – December 2011"
)

st.markdown("**Original Dataset Fields:**")

dataset_fields = [
    "Invoice Number",
    "Stock Code",
    "Product Description",
    "Quantity",
    "Invoice Date",
    "Unit Price",
    "Customer ID",
    "Country"
]

col1, col2 = st.columns(2)

with col1:
    for field in dataset_fields[:4]:
        st.markdown(f"- {field}")

with col2:
    for field in dataset_fields[4:]:
        st.markdown(f"- {field}")

st.info(
    "The original dataset contains historical online retail "
    "transactions. Cancelled invoices and invalid purchase "
    "records are excluded during preprocessing."
)


st.divider()


# --------------------------------------------------
# TECHNOLOGIES USED
# --------------------------------------------------

st.header("Technologies Used")

technologies = [
    ("Programming Language", "Python 3.11"),
    ("Data Processing", "Pandas, NumPy"),
    ("Machine Learning", "Scikit-learn, XGBoost"),
    ("Data Visualization", "Matplotlib, Seaborn, Plotly"),
    ("Web Application", "Streamlit"),
    ("Model Storage", "Joblib"),
    ("Dataset Format", "CSV, Excel")
]

for technology, tools in technologies:
    with st.container(border=True):
        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown(f"**{technology}**")

        with col2:
            st.write(tools)


st.divider()


# --------------------------------------------------
# MACHINE LEARNING MODELS
# --------------------------------------------------

st.header("Machine Learning Models")

models = [
    (
        "Linear Regression",
        "A baseline regression algorithm used to estimate "
        "the relationship between input features and order counts."
    ),
    (
        "Random Forest",
        "An ensemble learning algorithm that combines multiple "
        "decision trees to improve prediction performance."
    ),
    (
        "XGBoost",
        "A gradient boosting algorithm used for regression "
        "and predictive modelling."
    )
]

for model_name, description in models:
    with st.expander(model_name):
        st.write(description)


st.divider()


# --------------------------------------------------
# APPLICATION MODULES
# --------------------------------------------------

st.header("Application Modules")

modules = [
    ("Dashboard Overview", "Project summary and important statistics."),
    ("Order Prediction", "Predict daily customer order counts."),
    ("Forecasting", "Generate future multi-day order forecasts."),
    ("Batch Prediction", "Predict orders for multiple input records."),
    ("Analytics EDA", "Explore historical trends and patterns."),
    ("Model Performance", "Compare machine learning model results."),
    ("Prediction History", "View previously generated predictions."),
    ("Reports Center", "Download datasets, reports and results."),
    ("About Project", "View project documentation and information.")
]

for module, description in modules:
    with st.container(border=True):
        st.markdown(f"**{module}**")
        st.caption(description)


st.divider()


# --------------------------------------------------
# BEST MODEL INFORMATION
# --------------------------------------------------

st.header("Current Best Performing Model")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Best Model",
        "Random Forest"
    )

with col2:
    st.metric(
        "RMSE",
        "24.1425"
    )

st.markdown("""
Random Forest was identified as the best-performing model
based on the lowest RMSE among the compared models.

The evaluation uses a chronological train-test split,
which helps preserve the time-based nature of the dataset.
""")


st.divider()


# --------------------------------------------------
# PROJECT LIMITATIONS
# --------------------------------------------------

st.header("Project Limitations")

limitations = [
    "The dataset covers approximately one year of transactions.",
    "Marketing campaign information is not available.",
    "Explicit discount information is not available.",
    "Long-term forecasts may become less reliable as the "
    "forecasting horizon increases.",
    "Future customer demand may differ from historical patterns."
]

for limitation in limitations:
    st.markdown(f"- {limitation}")


st.divider()


# --------------------------------------------------
# PROJECT CONCLUSION
# --------------------------------------------------

st.header("Project Conclusion")

st.markdown("""
This project demonstrates how machine learning and data
analytics can support customer order forecasting.

It combines data preprocessing, feature engineering,
exploratory data analysis, model training, evaluation
and interactive forecasting in a single application.

The system provides a practical demonstration of
data-driven demand forecasting using historical
online retail transaction data.
""")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Number of Orders Prediction | Project Information"
)
