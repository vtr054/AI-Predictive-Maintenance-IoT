import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data(file_path):
    """Loads raw CSV data."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    return pd.read_csv(file_path)

def scale_features(df, feature_cols, scaler_path='models/scaler.joblib'):
    """
    Scales sensor features using StandardScaler.
    Saves the scaler for future inference.
    """
    print("Scaling sensor features...")
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    # Ensure models directory exists
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    return df, scaler

if __name__ == "__main__":
    # Test loading
    try:
        data = load_data('data/raw_sensor_data.csv')
        print(f"Successfully loaded {len(data)} rows.")
        
        sensor_cols = [col for col in data.columns if 'sensor' in col]
        processed_data, _ = scale_features(data, sensor_cols)
        print("Sample of scaled data:")
        print(processed_data[sensor_cols].head())
    except Exception as e:
        print(f"Error during preprocessing: {e}")
