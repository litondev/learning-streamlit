# streamlit_app_xgboost.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

st.title("Gradient Boosting Regression 🍫 Kurma (XGBoost)")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: pengaturan hyperparameter
n_estimators = st.sidebar.slider("Jumlah Pohon (n_estimators)", 10, 500, 100)
learning_rate = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.1)
max_depth = st.sidebar.slider("Max Depth Pohon", 1, 5, 3)

# Fit XGBoost Regressor
X = data[['Orang']].values
y = data['Kurma'].values

xgb = XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                   max_depth=max_depth, random_state=42, verbosity=0)
xgb.fit(X, y)

# Prediksi
y_pred = xgb.predict(X)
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
y_plot = xgb.predict(X_plot)

fig, ax = plt.subplots()
ax.scatter(X, y, color='orange', label='Data Asli 🍫', s=100)
ax.plot(X_plot, y_plot, color='green', label='Prediksi XGBoost —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
