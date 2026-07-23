import streamlit as st
import numpy as np
import joblib

# --- Load model artifacts ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("rf_model.joblib")
    scaler = joblib.load("scaler.joblib")
    feature_names = joblib.load("feature_names.joblib")
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

# --- Page setup ---
st.set_page_config(page_title="California Housing Price Predictor", page_icon="🏠")
st.title("🏠 California Housing Price Predictor")
st.write("Random Forest model trained on scaled California housing data.")

# --- Build input fields dynamically from feature names ---
st.subheader("Enter feature values")
inputs = []
cols = st.columns(2)
for i, name in enumerate(feature_names):
    with cols[i % 2]:
        # Checkboxes for one-hot encoded (0/1) columns, number input otherwise
        if set([0, 1]).issuperset(set([0, 1])) and ("ocean_proximity" in name):
            val = st.checkbox(name, value=False)
            inputs.append(1.0 if val else 0.0)
        else:
            val = st.number_input(name, value=0.0, format="%.4f")
            inputs.append(val)

# --- Predict ---
if st.button("Predict Price"):
    raw_input = np.array([inputs])
    scaled_input = scaler.transform(raw_input)
    prediction = model.predict(scaled_input)[0]
    st.success(f"Predicted Value: ${prediction * 100000:,.2f}")

st.caption("Note: median_house_value in the original dataset is in raw dollars; "
           "adjust the ' * 100000' scaling above if your target wasn't rescaled during training.")
