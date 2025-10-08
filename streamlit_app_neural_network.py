# streamlit_app_neural_network.py
import streamlit as st
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

st.title("Neural Network Regression 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: jumlah hidden layer dan neuron
hidden_layer_sizes = st.sidebar.slider("Hidden Layer Size (Neuron per Layer)", 1, 10, 5)

# Fit Neural Network
X = data[['Orang']]  # Features
y = data['Kurma']    # Target

nn = MLPRegressor(hidden_layer_sizes=(hidden_layer_sizes,), max_iter=1000, random_state=42)
nn.fit(X, y)

# Prediksi
data['Prediksi'] = nn.predict(X)

st.subheader("Prediksi Kurma 🍫")
st.write(data)

# Evaluasi
mse = mean_squared_error(y, data['Prediksi'])
r2 = r2_score(y, data['Prediksi'])
st.write(f"**MSE:** {mse:.2f}")
st.write(f"**R²:** {r2:.2f}")

# Visualisasi
st.subheader("Grafik Kurma Terjual vs Prediksi 🍫")
fig, ax = plt.subplots()
ax.scatter(data['Orang'], data['Kurma'], color='orange', label='Data Asli 🍫', s=100)
ax.plot(data['Orang'], data['Prediksi'], color='purple', label='Prediksi Neural Network —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
