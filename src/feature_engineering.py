import pandas as pd
import numpy as np

def create_rolling_features(df, window_size=10):
    """
    Creates rolling mean and standard deviation for sensor columns.
    Features are calculated per machine_id to avoid leakage.
    """
    print(f"Engineering rolling features (window={window_size})...")
    
    sensor_cols = [col for col in df.columns if 'sensor' in col]
    
    # Sort by machine and cycle to ensure time series integrity
    df = df.sort_values(['machine_id', 'cycle'])
    
    for col in sensor_cols:
        # Rolling Mean
        df[f'{col}_rolling_mean'] = df.groupby('machine_id')[col].transform(
            lambda x: x.rolling(window=window_size).mean()
        )
        # Rolling Std
        df[f'{col}_rolling_std'] = df.groupby('machine_id')[col].transform(
            lambda x: x.rolling(window=window_size).std()
        )
        
    # Drop rows with NaN from rolling (first N-1 rows of each machine)
    df = df.dropna().reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    from data_generator import generate_sensor_data
    
    # Simple test
    test_df = generate_sensor_data(n_machines=2)
    feat_df = create_rolling_features(test_df)
    print(f"Columns after engineeering: {feat_df.columns.tolist()}")
    print(f"Shape: {feat_df.shape}")
