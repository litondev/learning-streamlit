# streamlit_app_kmeans.py
import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

st.title("K-Means Clustering 🍫 Kurma")

# Sample data
data = pd.DataFrame({
    'Orang': [1,2,3,4,5,6,7,8,9,10],
    'Kurma': [3,5,7,9,11,13,14,15,17,19]
})

st.subheader("Data Kurma 🍫")
st.write(data)

# Sidebar: pilih jumlah cluster
k = st.sidebar.slider("Jumlah Cluster", min_value=1, max_value=5, value=2)

# Latih K-Means
kmeans = KMeans(n_clusters=k, random_state=42)
data['Cluster'] = kmeans.fit_predict(data[['Orang','Kurma']])

st.subheader("Hasil Clustering 🍫")
st.write(data)

# Visualisasi
st.subheader("Visualisasi Cluster 🍫")
fig, ax = plt.subplots()
colors = ['red','green','blue','orange','purple']
for cluster in range(k):
    cluster_data = data[data['Cluster']==cluster]
    ax.scatter(cluster_data['Orang'], cluster_data['Kurma'], 
               color=colors[cluster], label=f'Cluster {cluster}', s=100)

# Tampilkan centroid
centroids = kmeans.cluster_centers_
ax.scatter(centroids[:,0], centroids[:,1], color='black', marker='X', s=200, label='Centroid')
ax.set_xlabel('Orang Datang')
ax.set_ylabel('Kurma Terjual 🍫')
ax.legend()
ax.grid(True)
st.pyplot(fig)
