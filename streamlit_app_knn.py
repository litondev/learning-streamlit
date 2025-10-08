# streamlit_app_knn.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.title("K-Nearest Neighbors Regression 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: pilih jumlah tetangga
n_neighbors = st.sidebar.slider("Jumlah Tetangga (k)", 1, 10, 3)

# Fit KNN Regressor
X = data[['Orang']].values
y = data['Kurma'].values

knn = KNeighborsRegressor(n_neighbors=n_neighbors)
knn.fit(X, y)

# Prediksi
y_pred = knn.predict(X)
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
y_plot = knn.predict(X_plot)

fig, ax = plt.subplots()
ax.scatter(X, y, color='orange', label='Data Asli 🍫', s=100)
ax.plot(X_plot, y_plot, color='blue', label=f'Prediksi KNN (k={n_neighbors}) —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
