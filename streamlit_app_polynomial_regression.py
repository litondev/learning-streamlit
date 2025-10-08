# streamlit_app_polynomial_regression.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.title("Polynomial Regression 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: pilih derajat polinomial
degree = st.sidebar.slider("Derajat Polinomial", 1, 5, 2)

# Fit Polynomial Regression
X = data[['Orang']].values
y = data['Kurma'].values

poly = PolynomialFeatures(degree=degree)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

# Prediksi
y_pred = model.predict(X_poly)
data['Prediksi'] = y_pred

st.subheader("Prediksi Kurma 🍫")
st.write(data)

# Evaluasi
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)
st.write(f"**MSE:** {mse:.2f}")
st.write(f"**R²:** {r2:.2f}")

# Visualisasi
st.subheader("Grafik Kurma Terjual vs Prediksi 🍫")
X_plot = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
X_plot_poly = poly.transform(X_plot)
y_plot = model.predict(X_plot_poly)

fig, ax = plt.subplots()
ax.scatter(X, y, color='orange', label='Data Asli 🍫', s=100)
ax.plot(X_plot, y_plot, color='blue', label=f'Polynomial Degree {degree} —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
