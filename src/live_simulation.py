import time
import joblib
import pandas as pd
import numpy as np
import os
import sys

# Ensure we can import from the root if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_live_monitor(machine_id=1):
    """
    Simulates a live dashboard for an industrial IoT device.
    It generates streaming data and processes it through the trained AI model.
    """
    print("\n" + "="*50)
    print(f"INDUSTRIAL IoT LIVE MONITORING SYSTEM - MACHINE: #{machine_id}")
    print("="*50)
    
    # 1. Check for model files
    if not os.path.exists('models/model.joblib') or not os.path.exists('models/scaler.joblib'):
        print("Error: Trained model or scaler not found. Please run 'python main.py' first.")
        return
        
    # 2. Load the trained AI components
    model = joblib.load('models/model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    
    # 3. Initialize sensor baselines (Starting in a slightly degraded state for demo)
    temp = 75.0
    vib = 0.6
    pres = 95.0
    rpm = 1950.0

    print("Status: [ INITIALIZING SENSORS... ]")
    time.sleep(1)
    print("Status: [ MONITORING ACTIVE ]")
    print("-" * 60)
    print(f"{'Time':<5} | {'Temp':<8} | {'Vib':<8} | {'Pres':<8} | {'RPM':<8} | {'Status'}")
    print("-" * 60)
    
    try:
        # Simulate 30 cycles of data
        for cycle in range(1, 31):
            # Simulate real-time degradation: sensors get noisier and drift
            temp += np.random.normal(0.8, 0.3) 
            vib += np.random.normal(0.015, 0.01)
            pres -= np.random.normal(0.5, 0.2)
            rpm -= np.random.normal(5.0, 2.0)
            
            # Prepare feature vector (Matching the 12 features from training)
            # In a real system, you'd maintain a buffer and calculate actual rolling stats.
            # Here we simulate them for the demonstration.
            input_data = pd.DataFrame([{
                'sensor_temp': temp, 
                'sensor_vibration': vib, 
                'sensor_pressure': pres, 
                'sensor_rpm': rpm,
                'sensor_temp_rolling_mean': temp - 1.5, 
                'sensor_temp_rolling_std': 0.8,
                'sensor_vibration_rolling_mean': vib - 0.05, 
                'sensor_vibration_rolling_std': 0.02,
                'sensor_pressure_rolling_mean': pres + 1.2, 
                'sensor_pressure_rolling_std': 0.6,
                'sensor_rpm_rolling_mean': rpm + 10, 
                'sensor_rpm_rolling_std': 12.0
            }])
            
            # Reorder columns to match scaler training (Critical step)
            input_data = input_data[scaler.feature_names_in_]
            
            # Scale and Predict
            df_scaled = scaler.transform(input_data)
            prediction = model.predict(df_scaled)
            
            # Alert Logic
            status_text = "HEALTHY"
            if prediction[0] == 1:
                status_text = "!! FAILURE RISK !!"
            
            # UI Output
            print(f"{cycle:<5} | {temp:6.2f} C | {vib:6.3f}   | {pres:6.2f}   | {rpm:6.1f}   | {status_text}")
            
            if prediction[0] == 1:
                print("\n" + "!"*60)
                print(">>> PREDICTIVE ALERT: ANOMALY DETECTED BY AI MODEL <<<")
                print(">>> SYSTEM RECOGNIZES DEGRADATION PATTERN. SHUTDOWN INITIATED.")
                print("!"*60)
                break
                
            time.sleep(0.5) # Fast simulation speed
            
        if cycle == 30:
            print("\nMonitoring session ended without failure detection.")
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped by safety operator.")

if __name__ == "__main__":
    run_live_monitor()
