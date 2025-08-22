import streamlit as st

n_clusters = st.sidebar.slider(
    "Number of clusters",
    min_value=2,
    max_value=10,
    value=3,
    step=1,
    help="Choose the Number of clusters"
)

n_samples= st.sidebar.slider(
    "Number of samples",
    min_value=20,
    max_value=1000,
    value=100,
    step=10,
    help="Choose the number of samples"
)
#generate random data
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, y = make_blobs(
        n_samples=n_samples,
        n_features=2,
        centers=4,
        cluster_std=1.0,
        random_state=42
    )
import matplotlib.pyplot as plt
st.subheader(f"Original Data (Generated) having {n_samples} samples")
fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 1], c='lightgray', s=50, edgecolors='k', alpha=0.6)
ax.set_title("Original Dataset")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
st.pyplot(fig)
st.markdown("---")

#kmeans clustering
st.subheader(f"K-Means Clustering with k = {n_clusters}")
kmeans = KMeans(n_clusters=n_clusters,random_state=42, n_init=10)
kmeans.fit(X)

labels = kmeans.labels_
centers = kmeans.cluster_centers_
fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50, alpha=0.8)
# Plot the cluster centers as larger, distinct markers
ax.scatter(centers[:, 0], centers[:, 1], c='red', s=200, marker='X', label='Cluster Centers', edgecolors='k')
ax.set_title("Clustered Data")
ax.set_xlabel("Feaure 1")
ax.set_ylabel("Feature 2")
st.pyplot(fig)





