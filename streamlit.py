# streamlit_app_app.py
"""
Streamlit web app example
Features:
- Sidebar: upload CSV or use sample data
- Data preview and summary statistics
- Interactive charts (line, bar, scatter) with Plotly
- Simple ML: Linear Regression (scikit-learn) to predict a numeric column
- Download cleaned dataset

To run:
1) Create a virtualenv and install dependencies:
   pip install streamlit pandas numpy plotly scikit-learn
2) Run:
   streamlit run streamlit_app_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import StringIO

# Optional ML
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Streamlit Example App", layout="wide")

# --- Helper functions ---
@st.cache_data
def generate_sample_data(n=200):
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, n)
    y = 2.5 * x + rng.normal(0, 4, size=n)
    cat = rng.choice(["A", "B", "C"], size=n)
    df = pd.DataFrame({"x": x, "y": y, "category": cat})
    df["date"] = pd.date_range("2021-01-01", periods=n, freq="D")
    return df

@st.cache_data
def load_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        # try with semicolon delimiter
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=';')

# --- Sidebar ---
st.sidebar.title("Controls")
st.sidebar.markdown("Upload a CSV or use the sample dataset included.")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"]) 
use_sample = st.sidebar.checkbox("Use sample data (if no upload)", value=True)

if uploaded_file is not None:
    df = load_csv(uploaded_file)
elif use_sample:
    df = generate_sample_data()
else:
    st.sidebar.warning("Please upload a CSV or enable sample data.")
    st.stop()

# --- Main layout ---
st.title("📊 Simple Streamlit Website")
st.write("A starter app that shows data preview, charts, and a basic ML demo.")

# Data preview and basic info
with st.expander("Data preview and info", expanded=True):
    st.subheader("Dataframe")
    st.dataframe(df.head(200))
    st.write("Shape:", df.shape)
    st.write("Columns:", list(df.columns))

    # Show dtypes and nulls
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "#nulls": df.isna().sum(),
        "%null": (df.isna().mean() * 100).round(2)
    })
    st.table(info_df)

# Column selection for plotting
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
\st_col1, st_col2 = st.columns([2, 1])
with st_col1:
    st.subheader("Interactive charts")
    chart_type = st.selectbox("Chart type", ["Line", "Scatter", "Bar"], index=0)
    if numeric_cols:
        x_col = st.selectbox("X axis", options=numeric_cols + [c for c in df.columns if df[c].dtype == 'datetime64[ns]'] , index=0)
    else:
        x_col = st.selectbox("X axis", options=df.columns.tolist(), index=0)

    y_col = st.selectbox("Y axis", options=numeric_cols if numeric_cols else df.columns.tolist(), index=0)
    color_col = st.selectbox("Color (optional)", options=[None] + cat_cols, index=0)

    # Create chart
    try:
        if chart_type == "Line":
            fig = px.line(df, x=x_col, y=y_col, color=color_col if color_col else None, title=f"Line: {y_col} vs {x_col}")
        elif chart_type == "Scatter":
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col if color_col else None, title=f"Scatter: {y_col} vs {x_col}")
        else:  # Bar
            # For bar, aggregate by x
            agg = df.groupby(x_col)[y_col].mean().reset_index()
            fig = px.bar(agg, x=x_col, y=y_col, title=f"Bar (mean): {y_col} by {x_col}")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Could not build chart: {e}")

with st_col2:
    st.subheader("Summary statistics")
    if numeric_cols:
        st.write(df[numeric_cols].describe().T)
    else:
        st.write("No numeric columns to summarize.")

# Simple ML: Linear Regression
st.markdown("---")
st.header("🔮 Quick prediction (Linear Regression)")
if len(numeric_cols) >= 2:
    target = st.selectbox("Select target (numeric)", options=numeric_cols, index=len(numeric_cols)-1)
    features = st.multiselect("Select features (numeric)", options=[c for c in numeric_cols if c != target], default=[c for c in numeric_cols if c != target][:2])

    if st.button("Run Linear Regression"):
        if not features:
            st.warning("Please select at least one feature.")
        else:
            X = df[features].dropna()
            y = df.loc[X.index, target]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
            model = LinearRegression()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mse = mean_squared_error(y_test, preds)
            r2 = r2_score(y_test, preds)
            st.write(f"MSE: {mse:.4f}")
            st.write(f"R²: {r2:.4f}")
            coef_df = pd.DataFrame({"feature": features, "coefficient": model.coef_})
            st.table(coef_df)
else:
    st.info("Need at least two numeric columns for a regression demo.")

# Download cleaned data
st.markdown("---")
st.subheader("Download data")
csv = df.to_csv(index=False)
st.download_button(label="Download CSV", data=csv, file_name="data_export.csv", mime="text/csv")

# Footer
st.write("---")
st.write("Made with ❤️ — modify this app to fit your needs. For help, tell me what features you want next!")