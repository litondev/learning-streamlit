# streamlit_app_naive_bayes.py
import streamlit as st
import pandas as pd
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt

st.title("Naive Bayes Classification 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

# Buat kategori
def kategori(kurma):
    if kurma < 8:
        return 'Rendah 🍫'
    elif kurma <= 13:
        return 'Sedang 🍫'
    else:
        return 'Tinggi 🍫'

data['Kategori'] = data['Kurma'].apply(kategori)

st.subheader("Data Kurma 🍫")
st.write(data)

# Fit Naive Bayes
X = data[['Orang']]  # Features
y = data['Kategori']  # Target

nb = GaussianNB()
nb.fit(X, y)

# Prediksi
data['Prediksi'] = nb.predict(X)

st.subheader("Prediksi Kategori Kurma 🍫")
st.write(data)

# Visualisasi
st.subheader("Visualisasi Klasifikasi 🍫")
fig, ax = plt.subplots()
colors = {'Rendah 🍫':'red', 'Sedang 🍫':'green', 'Tinggi 🍫':'blue'}

for kategori_name, group in data.groupby('Prediksi'):
    ax.scatter(group['Orang'], group['Kurma'], 
               color=colors[kategori_name], label=kategori_name, s=100)

ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
