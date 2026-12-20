
import streamlit as st


def apply_style():
    st.markdown("""
    <style>
    /* Main application */
    .stApp {
        background-color: #f7f9fc;
        color: #263445;
        font-family: Arial, sans-serif;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #172b4d;
        border-right: 1px solid #243b60;
    }

    [data-testid="stSidebar"] * {
        color: #f1f5f9;
    }

    [data-testid="stSidebar"] a:hover {
        color: #8ec5ff;
    }

    /* Headings */
    h1, h2, h3 {
        color: #172b4d;
        font-weight: 600;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3e9f1;
        border-radius: 8px;
        padding: 18px;
        box-shadow: 0 1px 3px rgba(20, 40, 70, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b;
    }

    [data-testid="stMetricValue"] {
        color: #172b4d;
        font-weight: 600;
    }

    /* Buttons */
    .stButton > button {
        background-color: #245b9e;
        color: white;
        border: 1px solid #245b9e;
        border-radius: 6px;
        padding: 8px 18px;
        font-weight: 500;
    }

    .stButton > button:hover {
        background-color: #194779;
        border-color: #194779;
        color: white;
    }

    /* Inputs */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 6px;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid #e3e9f1;
        border-radius: 8px;
    }

    /* Dividers */
    hr {
        border-color: #e3e9f1;
    }
    </style>
    """, unsafe_allow_html=True)
