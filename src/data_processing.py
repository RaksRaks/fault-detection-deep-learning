"""
Data processing utilities for fault detection.
"""

import pandas as pd
import numpy as np


def load_sensor_data(filepath):
    """
    Load sensor data from CSV file.
    
    Args:
        filepath: Path to the data file
        
    Returns:
        DataFrame with sensor readings
    """
    df = pd.read_csv(filepath)
    
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
    
    return df


def handle_missing_values(df):
    """
    Handle missing values in sensor data.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    # Forward fill for short gaps
    df_filled = df.ffill(limit=5)
    
    # Interpolate remaining gaps
    df_filled = df_filled.interpolate(method='linear')
    
    # Drop any remaining NaN values
    df_filled = df_filled.dropna()
    
    return df_filled


def normalize_sensor_readings(df, sensor_columns):
    """
    Normalize sensor readings to similar scales.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        
    Returns:
        DataFrame with normalized readings
    """
    df = df.copy()
    
    for col in sensor_columns:
        mean = df[col].mean()
        std = df[col].std()
        df[col] = (df[col] - mean) / (std + 1e-8)
    
    return df


def create_sliding_windows(data, window_size=10, stride=1):
    """
    Create sliding windows from time series data.
    
    Args:
        data: Input array or DataFrame
        window_size: Size of each window
        stride: Step size between windows
        
    Returns:
        Array of windowed data
    """
    if isinstance(data, pd.DataFrame):
        data = data.values
    
    windows = []
    for i in range(0, len(data) - window_size + 1, stride):
        window = data[i:i + window_size]
        windows.append(window.flatten())
    
    return np.array(windows)


def separate_normal_abnormal(df, label_column='is_anomaly'):
    """
    Separate normal and abnormal data.
    
    Args:
        df: Input DataFrame
        label_column: Name of the label column
        
    Returns:
        Tuple of (normal_df, abnormal_df)
    """
    if label_column in df.columns:
        normal_df = df[df[label_column] == 0].copy()
        abnormal_df = df[df[label_column] == 1].copy()
        
        # Drop label column
        normal_df = normal_df.drop(columns=[label_column])
        abnormal_df = abnormal_df.drop(columns=[label_column])
    else:
        # If no labels, assume all data is normal
        normal_df = df.copy()
        abnormal_df = pd.DataFrame()
    
    return normal_df, abnormal_df


def add_temporal_context(df, sensor_columns, lags=[1, 2, 3]):
    """
    Add temporal context through lag features.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        lags: List of lag periods
        
    Returns:
        DataFrame with lag features
    """
    df = df.copy()
    
    for col in sensor_columns:
        for lag in lags:
            df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    df = df.dropna()
    
    return df


if __name__ == "__main__":
    print("Data processing module loaded successfully")
    print("Available functions:")
    print("  - load_sensor_data()")
    print("  - handle_missing_values()")
    print("  - normalize_sensor_readings()")
    print("  - create_sliding_windows()")
    print("  - separate_normal_abnormal()")
    print("  - add_temporal_context()")
