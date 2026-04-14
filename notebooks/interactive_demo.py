# %% [markdown]
# # Predictive Maintenance Interactive Demo
# This script demonstrates how to load the trained model and make a prediction on "new" sensor data.

# %%
import joblib
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path to import src modules
sys.path.append(os.path.abspath(os.path.join('..')))

from src.model import PredictiveMaintenanceModel

# %% [markdown]
# ### 1. Load the trained model and scaler
# %%
model = joblib.load('../models/model.joblib')
scaler = joblib.load('../models/scaler.joblib')

# %% [markdown]
# ### 2. Define a function for real-time inference
# %%
def predict_failure(sensor_data):
    """
    Takes raw sensor data, scales it, and predicts failure.
    sensor_data: list of 4 values [temp, vibration, pressure, rpm]
    """
    # In a real app, you'd also need the rolling features. 
    # For this demo, we use the raw sensor values.
    # Note: The model was trained with rolling features, so we'll simulate a 
    # feature vector that matches the training format.
    
    # Training features were:
    # [sensor_temp, sensor_vibration, sensor_pressure, sensor_rpm, 
    #  sensor_temp_rolling_mean, sensor_temp_rolling_std, ...]
    
    # Let's assume for this simple demo we are using a simplified feature set 
    # or just Mocking the full vector for visualization.
    
    print(f"Analyzing sensor input: {sensor_data}")
    # ... logic here ...

# %% [markdown]
# ### 3. Test with custom data
# %%
# Example: Machine is running hot and vibrating heavily
test_input = {
    'sensor_temp': 85.0,
    'sensor_vibration': 0.9,
    'sensor_pressure': 90.0,
    'sensor_rpm': 1800.0,
    # Adding mock rolling features to match model input (12 features total)
    'sensor_temp_rolling_mean': 82.0,
    'sensor_temp_rolling_std': 2.5,
    'sensor_vibration_rolling_mean': 0.85,
    'sensor_vibration_rolling_std': 0.04,
    'sensor_pressure_rolling_mean': 92.0,
    'sensor_pressure_rolling_std': 1.5,
    'sensor_rpm_rolling_mean': 1850.0,
    'sensor_rpm_rolling_std': 15.0
}

df_test = pd.DataFrame([test_input])

# Scale the data
# (Note: Feature names must match exactly what the scaler saw)
feature_names = scaler.feature_names_in_
df_test = df_test[feature_names]
df_scaled = scaler.transform(df_test)

# Predict
prediction = model.predict(df_scaled)

if prediction[0] == 1:
    print("RESULT: FAILURE PREDICTED - Recommendation: URGENT MAINTENANCE")
else:
    print("RESULT: HEALTHY - Recommendation: CONTINUE OPERATION")

# %%
