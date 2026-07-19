import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load the trained model
# -----------------------------
model = joblib.load("traffic_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# -----------------------------
# Page Settings
# -----------------------------
st.set_page_config(
    page_title="Traffic Congestion Prediction",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Traffic Congestion Prediction System")

st.write(
    "Predict the traffic congestion level using a Machine Learning model trained from NetLogo simulation data."
)

st.markdown("---")

# -----------------------------
# User Inputs
# -----------------------------
number_of_cars = st.number_input(
    "Number of Cars",
    min_value=0,
    max_value=100,
    value=40
)

acceleration = st.number_input(
    "Acceleration",
    min_value=0.001,
    max_value=0.100,
    value=0.010,
    format="%.3f"
)

deceleration = st.number_input(
    "Deceleration",
    min_value=0.001,
    max_value=0.100,
    value=0.050,
    format="%.3f"
)

max_patience = st.number_input(
    "Maximum Patience",
    min_value=1,
    max_value=100,
    value=50
)

st.markdown("---")

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Congestion"):

    input_df = pd.DataFrame(
        [[
            number_of_cars,
            acceleration,
            deceleration,
            max_patience
        ]],
        columns=feature_columns
    )

    prediction = model.predict(input_df)

    congestion = label_encoder.inverse_transform(prediction)[0]

    st.subheader("Prediction Result")

    if congestion == "High":
        st.error("🚨 High Traffic Congestion")

    elif congestion == "Medium":
        st.warning("⚠️ Medium Traffic Congestion")

    else:
        st.success("✅ Low Traffic Congestion")