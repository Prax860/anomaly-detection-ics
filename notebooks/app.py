# =========================================================
# ADVANCED STREAMLIT DASHBOARD FOR SWaT ICS IDS
# =========================================================

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="SWaT ICS Dashboard", layout="wide")

st.title("🔍 SWaT Industrial Control System Monitoring")

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed"

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    train_errors = np.load(DATA_DIR / "train_errors.npy", mmap_mode="r")
    test_errors  = np.load(DATA_DIR / "test_errors.npy", mmap_mode="r")
    return train_errors, test_errors

train_errors, test_errors = load_data()

# ---------------------------------------------------------
# SIDEBAR SETTINGS
# ---------------------------------------------------------
st.sidebar.header("⚙️ Detection Controls")

mean = float(train_errors.mean())
std  = float(train_errors.std())

k = st.sidebar.slider(
    "Threshold Multiplier",
    min_value=1.0,
    max_value=6.0,
    value=3.0,
    step=0.5
)

threshold = mean + k * std

# ---------------------------------------------------------
# ANOMALY DETECTION
# ---------------------------------------------------------
anomalies = (test_errors > threshold).astype(int)
anomaly_indices = np.where(anomalies == 1)[0]

# ---------------------------------------------------------
# METRICS PANEL
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Mean Error", f"{mean:.6f}")
col2.metric("Std Dev", f"{std:.6f}")
col3.metric("Threshold", f"{threshold:.6f}")
col4.metric("Detected Anomalies", int(anomalies.sum()))

st.divider()

# ---------------------------------------------------------
# RECONSTRUCTION ERROR TIMELINE
# ---------------------------------------------------------
st.subheader("📈 Reconstruction Error Timeline")

fig = go.Figure()

# Error line
fig.add_trace(go.Scatter(
    y=test_errors,
    mode="lines",
    name="Reconstruction Error"
))

# Threshold line
fig.add_hline(
    y=threshold,
    line_dash="dash",
    annotation_text="Threshold"
)

# Highlight anomaly points
fig.add_trace(go.Scatter(
    x=anomaly_indices,
    y=test_errors[anomaly_indices],
    mode="markers",
    name="Anomalies",
    marker=dict(size=4, color="red")
))

fig.update_layout(
    height=500,
    xaxis_title="Time Window",
    yaxis_title="Error"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# ANOMALY DENSITY ANALYSIS
# ---------------------------------------------------------
st.subheader("📊 Anomaly Density Overview")

window_size = st.slider("Density Window Size", 50, 1000, 200)

density = np.convolve(anomalies, np.ones(window_size), mode="same")

density_fig = go.Figure()
density_fig.add_trace(go.Scatter(y=density, mode="lines", name="Anomaly Density"))
density_fig.update_layout(height=300)

st.plotly_chart(density_fig, use_container_width=True)

# ---------------------------------------------------------
# TOP ANOMALY WINDOWS
# ---------------------------------------------------------
st.subheader("🚨 Highest Reconstruction Errors")

top_k = st.slider("Show Top Errors", 5, 50, 10)

top_indices = np.argsort(test_errors)[-top_k:]

st.write("Top anomaly window indices:")
st.write(top_indices.tolist())

# ---------------------------------------------------------
# SYSTEM INFO PANEL
# ---------------------------------------------------------
with st.expander("ℹ️ Dataset & Model Info"):
    st.write("Train Samples:", len(train_errors))
    st.write("Test Samples:", len(test_errors))
    st.write("Threshold Formula: mean + k × std")
