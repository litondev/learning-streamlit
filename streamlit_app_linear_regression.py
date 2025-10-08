# streamlit_app_linear_regression.py
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

st.title("Linear Regression 🍫 Kurma")

# Sidebar: Upload CSV atau pakai sample data
st.sidebar.header("Data Input")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
use_sample = st.sidebar.checkbox("Gunakan Sample Data")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
elif use_sample:
    # Sample data: X = orang datang, Y = kurma terjual
    data = pd.DataFrame({
        'Orang': [1,2,3,4,5,6],
        'Kurma': [3,5,7,9,11,13]
    })
else:
    st.warning("Silakan upload CSV atau pilih sample data.")
    st.stop()

st.subheader("Data")
st.write(data)

# Fit Linear Regression
X = data[['Orang']]  # Features
y = data['Kurma']    # Target

lr = LinearRegression()
lr.fit(X, y)

# Prediksi
data['Prediksi'] = lr.predict(X)

st.subheader("Prediksi Kurma 🍫")
st.write(data)

# Koefisien dan Intercept
st.write(f"**Koefisien (b1):** {lr.coef_[0]:.2f} 🍫 per orang")
st.write(f"**Intercept (b0):** {lr.intercept_:.2f} 🍫")

# Evaluasi
mse = mean_squared_error(y, data['Prediksi'])
r2 = r2_score(y, data['Prediksi'])
st.write(f"**MSE:** {mse:.2f}")
st.write(f"**R²:** {r2:.2f}")

# Visualisasi Prediksi vs Data Asli
st.subheader("Grafik Kurma Terjual vs Prediksi 🍫")
fig, ax = plt.subplots()
ax.scatter(data['Orang'], data['Kurma'], color='orange', label='Data Asli 🍫', s=100)
ax.plot(data['Orang'], data['Prediksi'], color='blue', label='Prediksi Linear Regression —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
