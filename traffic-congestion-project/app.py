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

# =====================================
# Sidebar
# =====================================

st.sidebar.title("🚗 Traffic Congestion")

st.sidebar.markdown("### Technologies")

st.sidebar.success("✅ NetLogo Simulation")
st.sidebar.success("✅ Random Forest")
st.sidebar.success("✅ Streamlit")
st.sidebar.success("✅ Python")

st.sidebar.markdown("---")

st.sidebar.metric(
    label="Dataset Size",
    value="203 Records"
)

st.sidebar.metric(
    label="Model Accuracy",
    value="80.49%"
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Developed for\n\n"
    "Complex Systems & Agent Technology"
)

st.title("🚗 Traffic Congestion Prediction System")

st.caption(
    "Machine Learning based traffic congestion prediction using "
    "NetLogo simulation data."
)

st.markdown("---")

st.markdown("---")

# -----------------------------
# User Inputs
# -----------------------------

st.subheader("📥 Input Parameters")

st.write(
    "Enter the traffic conditions below and click "
    "**Predict Congestion**."
)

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
if st.button(
    "🚦 Predict Congestion",
    use_container_width=True
):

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
probability = model.predict_proba(input_df)[0]

congestion = label_encoder.inverse_transform(prediction)[0]

st.markdown("---")
st.subheader("📊 Prediction Result")

if congestion == "High":
    st.error("🔴 HIGH TRAFFIC CONGESTION")
    st.write("Heavy traffic is expected. Delays are likely.")

elif congestion == "Medium":
    st.warning("🟡 MEDIUM TRAFFIC CONGESTION")
    st.write("Moderate traffic is expected.")

else:
    st.success("🟢 LOW TRAFFIC CONGESTION")
    st.write("Traffic flow is smooth.")

st.markdown("---")
st.subheader("📈 Prediction Confidence")

classes = label_encoder.classes_

for cls, prob in zip(classes, probability):

    st.write(f"**{cls}**")

    st.progress(float(prob))

    st.write(f"{prob*100:.2f}%")