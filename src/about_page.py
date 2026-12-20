
import streamlit as st

st.set_page_config(
    page_title="About | Number of Orders Prediction",
    page_icon="ℹ️",
    layout="wide"
)

st.title("ℹ️ About Number of Orders Prediction")

st.markdown("""
## Project Overview

The Number of Orders Prediction System is a machine learning
based application designed to predict future customer orders
using historical retail transaction data.

The system analyzes historical purchasing patterns, identifies
trends and generates daily and multi-day order forecasts.

Its purpose is to help businesses improve inventory planning,
demand forecasting and operational decision-making.
""")

st.divider()

# PROJECT OBJECTIVES

st.header("🎯 Project Objectives")

objectives = [
    "Analyze historical customer transaction data.",
    "Clean and preprocess retail transaction records.",
    "Perform Exploratory Data Analysis (EDA).",
    "Create date-based and lag-based predictive features.",
    "Train and compare multiple machine learning models.",
    "Predict future daily customer orders.",
    "Generate weekly and monthly forecasting outputs.",
    "Provide an interactive analytics dashboard."
]

for objective in objectives:
    st.markdown(f"- {objective}")


st.divider()

# DATASET INFORMATION

st.header("📂 Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Original Records", "541,909")
col2.metric("Original Columns", "8")
col3.metric("Source", "UCI Repository")

st.markdown("""
**Dataset:** Online Retail Dataset

**Source:** UCI Machine Learning Repository

**Period:** December 2010 – December 2011

**Dataset Fields:**
- Invoice Number
- Stock Code
- Product Description
- Quantity
- Invoice Date
- Unit Price
- Customer ID
- Country

The dataset contains historical online retail transactions.
Cancelled invoices and invalid purchase records are excluded
during preprocessing.
""")


st.divider()

# TECHNOLOGIES

st.header("💻 Technologies Used")

technologies = {
    "Programming Language": "Python 3.11",
    "Data Processing": "Pandas, NumPy",
    "Machine Learning": "Scikit-learn, XGBoost",
    "Data Visualization": "Matplotlib, Seaborn, Plotly",
    "Web Application": "Streamlit",
    "Model Storage": "Joblib",
    "Dataset Format": "CSV, Excel"
}

for technology, tools in technologies.items():
    st.markdown(f"**{technology}:** {tools}")


st.divider()

# MACHINE LEARNING MODELS

st.header("🤖 Machine Learning Models")

models = [
    ("Linear Regression", "Baseline regression model."),
    ("Random Forest", "Ensemble learning model using multiple decision trees."),
    ("XGBoost", "Gradient boosting based regression model.")
]

for model_name, description in models:
    with st.expander(model_name):
        st.write(description)


st.divider()

# PROJECT MODULES

st.header("⚙️ Application Modules")

modules = [
    "Dashboard Overview",
    "Order Prediction",
    "Daily and Multi-day Forecasting",
    "Batch Prediction",
    "Analytics and Exploratory Data Analysis",
    "Model Performance Evaluation",
    "Prediction History",
    "Reports and Download Center",
    "About Project"
]

for module in modules:
    st.markdown(f"- {module}")


st.divider()

# MODEL RESULT

st.header("📈 Current Best Model")

st.markdown("""
The current model comparison identifies **Random Forest**
as the best-performing model based on the lowest RMSE.

**RMSE:** 24.1425

The model performance should be interpreted using the
test dataset and the chronological evaluation approach.
""")


st.divider()

# LIMITATIONS

st.header("⚠️ Project Limitations")

st.markdown("""
- The dataset covers approximately one year of transactions.
- Marketing campaign and explicit discount information
  are not available in the original dataset.
- Long-term forecasts may become less reliable as the
  forecasting horizon increases.
- The dataset represents historical retail activity,
  so future demand may change.
""")


st.divider()

# FOOTER

st.markdown("""
### Project Conclusion

This project demonstrates how machine learning and data
analytics can support customer order forecasting.

It combines data preprocessing, feature engineering,
model training, evaluation and interactive forecasting
in one application.
""")

st.caption("Number of Orders Prediction | Project Information")
