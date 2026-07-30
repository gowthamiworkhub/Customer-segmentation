import streamlit as st
import pickle
import numpy as np
import os

st.set_page_config(page_title="Customer Segmentation")

st.title("Customer Segmentation using K-Means")

# Check model files
if not os.path.exists("kmeans_model.pkl"):
    st.error("kmeans_model.pkl not found")
    st.stop()

if not os.path.exists("scaler.pkl"):
    st.error("scaler.pkl not found")
    st.stop()

# Load model and scaler
with open("kmeans_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

income = st.number_input("Annual Income (k$)", min_value=0, max_value=200, value=50)

score = st.number_input("Spending Score (1-100)", min_value=0, max_value=100, value=50)

if st.button("Predict Cluster"):
    sample = np.array([[income, score]])
    sample_scaled = scaler.transform(sample)
    cluster = model.predict(sample_scaled)

    st.success(f"Customer belongs to Cluster {cluster[0]}")