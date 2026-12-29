import streamlit as st
import joblib
import os
from datetime import datetime

# Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model and vectorizer paths
MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "logistic_regression.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR, "Models", "tfidf_vectorizer.pkl"
)

# Load trained model
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()
