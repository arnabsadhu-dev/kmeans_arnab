import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Set the page title and a brief description
st.set_page_config(page_title="K-Means Clustering App", layout="centered")
st.title("K-Means Clustering Visualization")
st.write(
    "This interactive app demonstrates the K-Means clustering algorithm on a dataset you provide or a randomly generated one.")
st.write("Adjust the parameters on the sidebar to see how the clustering changes.")

# --- Sidebar for user input ---
st.sidebar.header("Parameters")

# User input for number of clusters
n_clusters = st.sidebar.slider(
    "Number of Clusters (k)",
    min_value=2,
    max_value=10,
    value=3,
    step=1,
    help="Select the number of clusters to form."
)

# User input for file upload
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Read the uploaded CSV file into a DataFrame
    df = pd.read_csv(uploaded_file)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Select Features")

    # Allow the user to select two columns for clustering
    all_columns = df.columns.tolist()
    feature1 = st.sidebar.selectbox("Select Feature 1 (X-axis)", all_columns)
    feature2 = st.sidebar.selectbox("Select Feature 2 (Y-axis)", all_columns)

    # Check if the selected features are numerical and valid
    if pd.api.types.is_numeric_dtype(df[feature1]) and pd.api.types.is_numeric_dtype(df[feature2]):
        X = df[[feature1, feature2]].to_numpy()
        st.subheader("Original Data from CSV")

        # Plot the original, unclustered data from the CSV
        fig, ax = plt.subplots()
        ax.scatter(X[:, 0], X[:, 1], c='lightgray', s=50, edgecolors='k', alpha=0.6)
        ax.set_title("Original Dataset")
        ax.set_xlabel(feature1)
        ax.set_ylabel(feature2)
        st.pyplot(fig)
        st.markdown("---")

    else:
        st.error("Please select two numerical features to perform clustering.")
        X = None

else:
    # --- Data Generation (Fallback) ---
    # User input for number of samples for the generated data
    n_samples = st.sidebar.slider(
        "Number of Data Points",
        min_value=100,
        max_value=1000,
        value=300,
        step=50,
        help="Select the total number of data points to generate."
    )
    # Generate a synthetic dataset using make_blobs
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=2,
        centers=4,
        cluster_std=1.0,
        random_state=42
    )

    st.subheader("Original Data (Generated)")
    # Plot the original, unclustered data
    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c='lightgray', s=50, edgecolors='k', alpha=0.6)
    ax.set_title("Original Dataset")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    st.pyplot(fig)
    st.markdown("---")

# --- K-Means Clustering ---
if X is not None:
    st.subheader(f"K-Means Clustering with k = {n_clusters}")

    try:
        # Initialize the KMeans model with the user's selected number of clusters
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

        # Fit the model to the data
        kmeans.fit(X)

        # Get the cluster labels and centers
        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        # Plot the clustered data
        fig, ax = plt.subplots()

        # Plot data points, colored by their assigned cluster
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50, alpha=0.8)

        # Plot the cluster centers as larger, distinct markers
        ax.scatter(centers[:, 0], centers[:, 1], c='red', s=200, marker='X', label='Cluster Centers', edgecolors='k')

        ax.set_title(f"Clustering Results with {n_clusters} Clusters")
        ax.set_xlabel(feature1 if uploaded_file else "Feature 1")
        ax.set_ylabel(feature2 if uploaded_file else "Feature 2")

        # Add a legend for the cluster centers
        ax.legend()

        # Display the plot in Streamlit
        st.pyplot(fig)

        st.markdown("---")

        # Display information about the results
        st.write(f"**Number of Clusters:** {n_clusters}")
        st.write(f"**Cluster Centers:**")
        st.write(centers)

    except ValueError as e:
        # Catch a specific error that can occur if n_clusters is too high for the data
        st.error(f"An error occurred: {e}. Please reduce the number of clusters or check your data.")
    except Exception as e:
        # Catch any other unexpected errors
        st.error(f"An unexpected error occurred: {e}")
