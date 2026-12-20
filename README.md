# Number of Orders Prediction



## Project Overview



Number of Orders Prediction is a machine learning-based application that predicts future customer orders using historical retail transaction data.



The project combines data preprocessing, exploratory data analysis, feature engineering, machine learning model training, forecasting and interactive visualization through Streamlit.



## Objectives



\- Analyze historical retail transaction data.

\- Clean and preprocess transaction records.

\- Perform Exploratory Data Analysis (EDA).

\- Create date-based and lag-based predictive features.

\- Train and compare machine learning models.

\- Predict future daily customer orders.

\- Generate multi-day forecasts.

\- Provide an interactive analytics dashboard.



## Dataset Information



\*\*Dataset:\*\* Online Retail Dataset  

\*\*Source:\*\* UCI Machine Learning Repository  

\*\*Original Records:\*\* 541,909  

\*\*Original Columns:\*\* 8  

\*\*Period:\*\* December 2010 â€“ December 2011



The dataset contains invoice number, stock code, product description, quantity, invoice date, unit price, customer ID and country.



## Technologies Used



| Category | Technologies |

|---|---|

| Programming | Python 3.11 |

| Data Processing | Pandas, NumPy |

| Machine Learning | Scikit-learn, XGBoost |

| Visualization | Matplotlib, Seaborn, Plotly |

| Web Application | Streamlit |

| Model Storage | Joblib |



## Machine Learning Models



1\. Linear Regression

2\. Random Forest

3\. XGBoost



\*\*Selected Best Model:\*\* Random Forest



## Model Evaluation



| Metric | Result |

|---|---:|

| MAE | 18.3387 |

| RMSE | 24.1425 |

| RÂ² Score | 0.6257 |

| MAPE | 27.4313% |



Evaluation uses a chronological train-test split.



## Application Modules



\- Dashboard Overview

\- Order Prediction

\- Forecasting

\- Batch Prediction

\- Analytics EDA

\- Model Performance

\- Prediction History

\- Reports \& Download Center

\- About Project



## Project Structure



```text

Number\_of\_Orders\_Prediction/

â”‚

â”œâ”€â”€ dataset/

â”‚   â”œâ”€â”€ raw/

â”‚   â””â”€â”€ processed/

â”‚

â”œâ”€â”€ models/

â”‚   â”œâ”€â”€ best\_model.joblib

â”‚   â”œâ”€â”€ all\_models.joblib

â”‚   â””â”€â”€ feature\_columns.joblib

â”‚

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ app.py

â”‚   â”œâ”€â”€ data\_preprocessing.py

â”‚   â”œâ”€â”€ eda\_analysis.py

â”‚   â”œâ”€â”€ feature\_engineering.py

â”‚   â”œâ”€â”€ model\_training.py

â”‚   â”œâ”€â”€ model\_evaluation.py

â”‚   â””â”€â”€ pages/

â”‚

â”œâ”€â”€ reports/

â”‚   â”œâ”€â”€ eda/

â”‚   â””â”€â”€ evaluation/

â”‚

â”œâ”€â”€ outputs/

â”‚

â”œâ”€â”€ batch\_input.csv

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md

```



## Installation



Install Python 3.11 and create a virtual environment:



```powershell

py -3.11 -m venv venv

```



Install dependencies:



```powershell

venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



## Run the Application



```powershell

venv\\Scripts\\python.exe -m streamlit run src\\app.py

```



Open the application in your browser:



```text

http://localhost:8501

```



## Project Limitations



\- The dataset covers approximately one year of transactions.

\- Marketing campaign information is unavailable.

\- Explicit discount information is unavailable.

\- Long-term forecasting may be less reliable.

\- Future customer demand may differ from historical patterns.



## Conclusion



This project demonstrates the application of machine learning and data analytics in retail order forecasting. It provides an integrated platform for data analysis, model evaluation and future order prediction.


