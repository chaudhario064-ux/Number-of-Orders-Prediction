# Number of Orders Prediction

A Machine Learning-based application for predicting future daily customer orders using historical retail transaction data.

## Project Overview

Number of Orders Prediction is a retail demand forecasting project developed using Python, Machine Learning and Streamlit.

The application analyzes historical transaction data, performs exploratory data analysis, engineers predictive features, compares machine learning models and generates future order predictions.

## Objectives

- Analyze historical retail transaction data.
- Clean and preprocess transaction records.
- Perform Exploratory Data Analysis (EDA).
- Develop date-based, lag-based and rolling statistical features.
- Train and compare multiple machine learning models.
- Predict future daily customer orders.
- Generate multi-day forecasts.
- Provide interactive dashboards and downloadable reports.

## Dataset Information

| Detail | Description |
|---|---|
| Dataset | Online Retail Dataset |
| Source | UCI Machine Learning Repository |
| Original Records | 541,909 |
| Original Columns | 8 |
| Data Period | December 2010 – December 2011 |

The dataset includes invoice number, stock code, product description, quantity, invoice date, unit price, customer ID and country.

## Technologies Used

- **Programming:** Python 3.11
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit
- **Model Storage:** Joblib

## Machine Learning Models

The following models were trained and compared:

1. Linear Regression
2. Random Forest
3. XGBoost

**Selected Best Model:** Random Forest

## Model Evaluation

The selected model was evaluated using a chronological train-test split.

| Evaluation Metric | Result |
|---|---:|
| MAE | 18.3387 |
| RMSE | 24.1425 |
| R² Score | 0.6257 |
| MAPE | 27.4313% |

## Application Modules

1. Dashboard Overview
2. Order Prediction
3. Forecasting
4. Batch Prediction
5. Analytics EDA
6. Model Performance
7. Prediction History
8. Reports & Download Center
9. About Project

## Project Structure

```text
Number_of_Orders_Prediction/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│
├── reports/
│   ├── eda/
│   └── evaluation/
│
├── src/
│   ├── app.py
│   ├── data_preprocessing.py
│   ├── eda_analysis.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── pages/
│
├── batch_input.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/chaudhario064-ux/Number-of-Orders-Prediction.git
```

**2. Open the project directory**

```bash
cd Number-of-Orders-Prediction
```

**3. Create a virtual environment**

```bash
py -3.11 -m venv venv
```

**4. Install dependencies**

```bash
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Application

```bash
venv\Scripts\python.exe -m streamlit run src\app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Project Limitations

- The dataset covers approximately one year of transactions.
- Marketing campaign information is unavailable.
- Explicit discount information is unavailable.
- Long-term forecasts may be less reliable.
- Future customer demand may differ from historical patterns.

## Conclusion

This project demonstrates how machine learning and data analytics can be used for retail order forecasting. It combines data preprocessing, feature engineering, model evaluation and interactive visualization into one application.

## Author

**Om Lomesh Chaudhari**

GitHub: [chaudhario064-ux](https://github.com/chaudhario064-ux)

---

*Developed as a Machine Learning and Data Analytics project.*