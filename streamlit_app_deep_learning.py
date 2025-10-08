# streamlit_app_deep_learning.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

st.title("Deep Learning Regression 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: pengaturan hidden layer
neurons_layer1 = st.sidebar.slider("Neuron Layer 1", 1, 10, 5)
neurons_layer2 = st.sidebar.slider("Neuron Layer 2", 1, 10, 3)
epochs = st.sidebar.slider("Epochs", 100, 2000, 500)

# Features dan Target
X = data[['Orang']].values
y = data['Kurma'].values

# Standarisasi fitur
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Build Deep Learning Model
model = Sequential()
model.add(Dense(neurons_layer1, activation='relu', input_dim=1))
model.add(Dense(neurons_layer2, activation='relu'))
model.add(Dense(1))  # Output layer

model.compile(optimizer='adam', loss='mse')
model.fit(X_scaled, y, epochs=epochs, verbose=0)

# Prediksi
y_pred = model.predict(X_scaled).flatten()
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
fig, ax = plt.subplots()
ax.scatter(data['Orang'], data['Kurma'], color='orange', label='Data Asli 🍫', s=100)
ax.plot(data['Orang'], data['Prediksi'], color='red', label='Prediksi Deep Learning —')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
