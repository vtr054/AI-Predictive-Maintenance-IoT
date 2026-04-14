import pandas as pd
import numpy as np
import os

def generate_sensor_data(n_machines=10, max_cycles=300):
    """
    Simulates IoT sensor data for predictive maintenance.
    Each machine degrades over time until failure.
    """
    print(f"Generating synthetic data for {n_machines} machines...")
    
    all_data = []

    for machine_id in range(1, n_machines + 1):
        # Random time-to-failure (TTF) for each machine
        ttf = np.random.randint(100, max_cycles)
        
        # Base sensor values
        temp_base = 60 + np.random.normal(0, 2)
        vib_base = 0.5 + np.random.normal(0, 0.05)
        pres_base = 100 + np.random.normal(0, 5)
        rpm_base = 2000 + np.random.normal(0, 50)

        for cycle in range(1, ttf + 1):
            # Degradation factor: increases as cycle approaches TTF
            degradation = (cycle / ttf) ** 2
            
            # Simulate sensor drift
            temp = temp_base + (degradation * 20) + np.random.normal(0, 1)
            vib = vib_base + (degradation * 0.5) + np.random.normal(0, 0.02)
            pres = pres_base - (degradation * 15) + np.random.normal(0, 2)
            rpm = rpm_base - (degradation * 200) + np.random.normal(0, 10)
            
            # Label: 1 if within 30 cycles of failure, else 0
            # Industry standard for "Predictive" maintenance (early warning)
            label = 1 if (ttf - cycle) <= 30 else 0
            
            all_data.append({
                'machine_id': machine_id,
                'cycle': cycle,
                'sensor_temp': temp,
                'sensor_vibration': vib,
                'sensor_pressure': pres,
                'sensor_rpm': rpm,
                'failure': label
            })

    df = pd.DataFrame(all_data)
    return df

if __name__ == "__main__":
    # Ensure data directory exists
    if not os.path.exists('data'):
        os.makedirs('data')
        
    # Generate data
    df = generate_sensor_data(n_machines=20)
    
    # Save to CSV
    output_path = 'data/raw_sensor_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Total records: {len(df)}")
    print(f"Failure distribution:\n{df['failure'].value_counts()}")
