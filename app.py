import streamlit as st

from src.anomaly_utils import (
    load_data,
    preprocess_data,
    load_model,
    plot_anomalies
)

st.set_page_config(
    page_title="Isolation Forest",
    layout="wide"
)

st.title("🚨 Anomaly Detection using Isolation Forest")

st.markdown(
    """
    This application identifies anomalous observations
    in the Penguins dataset using Isolation Forest.
    """
)

# Load Dataset
df = load_data()

st.subheader("Dataset Preview")

st.dataframe(df.head())

# Preprocessing
X_scaled, df_clean = preprocess_data(df)

# Load Model
model = load_model()

# Predictions
predictions = model.predict(X_scaled)

df_clean["Anomaly"] = predictions

# Convert Labels
df_clean["Status"] = df_clean["Anomaly"].map(
    {
        1: "Normal",
        -1: "Anomaly"
    }
)

# Visualization
st.subheader("Anomaly Visualization")

fig = plot_anomalies(df_clean)

st.pyplot(fig)

# Results
st.subheader("Detection Results")

st.dataframe(df_clean.head())

# Statistics
st.subheader("Anomaly Statistics")

normal_count = (df_clean["Anomaly"] == 1).sum()
anomaly_count = (df_clean["Anomaly"] == -1).sum()

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Normal Records",
        normal_count
    )

with col2:
    st.metric(
        "Anomalies Detected",
        anomaly_count
    )

# Distribution
st.subheader("Distribution")

st.bar_chart(
    df_clean["Status"].value_counts()
)

# Anomaly Records
st.subheader("Detected Anomalies")

anomalies = df_clean[
    df_clean["Anomaly"] == -1
]

st.dataframe(anomalies)