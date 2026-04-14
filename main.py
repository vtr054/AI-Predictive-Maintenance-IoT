import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_preprocessing import load_data, scale_features
from src.feature_engineering import create_rolling_features
from src.model import PredictiveMaintenanceModel
from src.evaluate import evaluate_model, plot_feature_importance, plot_sensor_trends

def run_pipeline():
    print("Starting AI-Powered Predictive Maintenance Pipeline...")

    # 1. Load Data
    data_path = 'data/raw_sensor_data.csv'
    if not os.path.exists(data_path):
        print("Raw data not found. Please run src/data_generator.py first.")
        return

    df = load_data(data_path)

    # 2. Feature Engineering
    df_engineered = create_rolling_features(df, window_size=10)

    # 3. Preprocessing (Scaling)
    # Define features and target
    target_col = 'failure'
    drop_cols = ['machine_id', 'cycle', target_col]
    feature_cols = [col for col in df_engineered.columns if col not in drop_cols]
    
    df_processed, scaler = scale_features(df_engineered, feature_cols)

    # 4. Split Data
    X = df_processed[feature_cols]
    y = df_processed[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Training
    model_obj = PredictiveMaintenanceModel()
    model_obj.train(X_train, y_train)
    model_obj.save()

    # 6. Evaluation
    y_pred = model_obj.predict(X_test)
    evaluate_model(y_test, y_pred)
    
    # 7. Visualization
    plot_feature_importance(model_obj.model, feature_cols)
    
    # Plot trends for Machine ID 1 as an example
    plot_sensor_trends(df, machine_id=1)

    print("\nPipeline completed successfully!")
    print("Check 'outputs/' and 'images/' folders for results.")

    # 8. Alert Logic Simulation
    print("\n--- Real-Time Alert Simulation ---")
    latest_reading = X_test.iloc[-1:].copy()
    prediction = model_obj.predict(latest_reading)
    if prediction[0] == 1:
        print("ALERT: HIGH FAILURE RISK DETECTED for this device! Schedule maintenance immediately.")
    else:
        print("SYSTEM NORMAL: No immediate maintenance required.")

if __name__ == "__main__":
    run_pipeline()
