
import streamlit as st
import joblib
import numpy as np
import pandas as pd # Needed for creating DataFrame from input for column names

# Load the trained model and scaler
@st.cache_resource # Cache the model and scaler to avoid reloading on every rerun
def load_model_and_scaler():
    model = joblib.load('random_forest_model.joblib')
    scaler = joblib.load('minmax_scaler.joblib')
    return model, scaler

model, scaler = load_model_and_scaler()

# Define the feature names as used during training
# This assumes the original X.columns are available or explicitly defined
# For this example, I'll use the column names from your notebook's X DataFrame
# In a real app, you might hardcode these or load them from a file.
feature_names = [
    'longitude', 'latitude', 'housing_median_age', 'total_rooms',
    'total_bedrooms', 'population', 'households', 'median_income',
    'ocean_proximity_INLAND', 'ocean_proximity_ISLAND',
    'ocean_proximity_NEAR BAY', 'ocean_proximity_NEAR OCEAN'
]

# Streamlit App Title
st.title('California Housing Price Predictor')
st.write('Predict the median house value based on various features.')

# Create input fields for each feature
input_data = {}
for feature in feature_names:
    if 'ocean_proximity' in feature:
        # For one-hot encoded features, use checkboxes or selectboxes
        # For simplicity, we'll assume a default (False) and let user pick if True for now
        input_data[feature] = st.checkbox(f'{feature.replace("ocean_proximity_", "").replace("_", " ")}', value=False)
    else:
        input_data[feature] = st.number_input(f'Enter {feature.replace("_", " ")}:', value=0.0)

# Make prediction button
if st.button('Predict Price'):
    # Convert input data to DataFrame to ensure correct column order for scaling
    input_df = pd.DataFrame([input_data])
    
    # Ensure boolean columns are treated as 0 or 1 for scaling
    for col in input_df.columns:
        if input_df[col].dtype == 'bool':
            input_df[col] = input_df[col].astype(int)

    # Scale the input data
    scaled_input = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(scaled_input)[0]
    
    st.success(f'Predicted Median House Value: ${prediction:,.2f}')
```

**How to use these files with Streamlit:**

1.  **Save the `streamlit_app.py` file:** Copy the Python code above and save it as `streamlit_app.py` in the same directory where `random_forest_model.joblib` and `minmax_scaler.joblib` are located.
2.  **Install Streamlit:** If you don't have it installed, open your terminal or command prompt and run: `pip install streamlit`
3.  **Run the Streamlit app:** Navigate to the directory where you saved the files in your terminal and run: `streamlit run streamlit_app.py`

This will launch the Streamlit application in your web browser, allowing you to input values and get predictions.