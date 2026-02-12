# =========================================================
# STREAMLIT UI FOR SWaT ANOMALY DETECTION
# =========================================================

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "anomaly-detection-ics" / "processed"

st.title("🔍 SWaT ICS Anomaly Detection Dashboard")

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    train_errors = np.load(DATA_DIR / "X_train.npy")
    test_errors  = np.load(DATA_DIR / "X_test.npy")
    return train_errors, test_errors

train_errors, test_errors = load_data()

# ---------------------------------------------------------
# THRESHOLD CONTROL
# ---------------------------------------------------------
mean = train_errors.mean()
std  = train_errors.std()

threshold = st.slider(
    "Threshold Multiplier (mean + k*std)",
    min_value=1.0,
    max_value=6.0,
    value=3.0,
    step=0.5
)

threshold_val = mean + threshold * std

anomalies = (test_errors > threshold_val).astype(int)

st.write("### Threshold Value:", threshold_val)
st.write("### Total Anomalies Detected:", anomalies.sum())

# ---------------------------------------------------------
# PLOT GRAPH
# ---------------------------------------------------------
fig = go.Figure()

fig.add_trace(go.Scatter(
    y=test_errors,
    mode="lines",
    name="Reconstruction Error"
))

fig.add_hline(
    y=threshold_val,
    line_dash="dash",
    annotation_text="Threshold"
)

st.plotly_chart(fig, use_container_width=True)
