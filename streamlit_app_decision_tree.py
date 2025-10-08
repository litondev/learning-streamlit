# streamlit_app_decision_tree.py
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

st.title("Decision Tree Regression 🍫 Kurma")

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

# Fit Decision Tree
X = data[['Orang']]  # Features
y = data['Kurma']    # Target

regressor = DecisionTreeRegressor(max_depth=3, random_state=42)
regressor.fit(X, y)

# Prediksi
data['Prediksi'] = regressor.predict(X)

st.subheader("Prediksi Kurma 🍫")
st.write(data)

# Evaluasi
mse = mean_squared_error(y, data['Prediksi'])
r2 = r2_score(y, data['Prediksi'])
st.write(f"**MSE:** {mse:.2f}")
st.write(f"**R²:** {r2:.2f}")

# Visualisasi Decision Tree
st.subheader("Visualisasi Decision Tree")
fig, ax = plt.subplots(figsize=(8,4))
plot_tree(regressor, feature_names=['Orang'], filled=True, rounded=True)
st.pyplot(fig)
