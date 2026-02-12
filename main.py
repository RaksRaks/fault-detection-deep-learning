"""
Main script for fault detection using autoencoders.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from src.data_processing import handle_missing_values, normalize_sensor_readings
from src.autoencoder import AnomalyDetector, calculate_anomaly_score


def main():
    """Run the complete fault detection pipeline."""
    
    print("="*60)
    print("Fault Detection Pipeline")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    # Replace with your actual data file
    # df = pd.read_csv('data/sensor_data.csv')
    
    # For demonstration, create synthetic data
    np.random.seed(42)
    n_normal = 900
    n_anomaly = 100
    n_features = 10
    
    # Normal operation data
    normal_data = np.random.normal(0, 1, (n_normal, n_features))
    
    # Anomalous data (shifted distribution)
    anomaly_data = np.random.normal(3, 2, (n_anomaly, n_features))
    
    # Combine data
    X = np.vstack([normal_data, anomaly_data])
    y = np.hstack([np.zeros(n_normal), np.ones(n_anomaly)])
    
    # Create DataFrame
    sensor_cols = [f'sensor_{i+1}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=sensor_cols)
    df['is_anomaly'] = y
    
    print(f"Data shape: {df.shape}")
    print(f"Anomaly rate: {y.mean()*100:.1f}%")
    
    # Handle missing values
    print("\n2. Handling missing values...")
    df = handle_missing_values(df)
    
    # Normalize sensor readings
    print("\n3. Normalizing sensor readings...")
    df = normalize_sensor_readings(df, sensor_cols)
    
    # Split data
    print("\n4. Splitting data...")
    # Use only normal data for training
    normal_df = df[df['is_anomaly'] == 0].copy()
    
    train_size = int(0.7 * len(normal_df))
    val_size = int(0.15 * len(normal_df))
    
    train_df = normal_df.iloc[:train_size]
    val_df = normal_df.iloc[train_size:train_size+val_size]
    
    # Test set includes remaining normal data plus all anomalous data
    remaining_normal = normal_df.iloc[train_size+val_size:]
    anomalous_df = df[df['is_anomaly'] == 1].copy()
    test_df = pd.concat([remaining_normal, anomalous_df])
    
    print(f"Train set (normal only): {train_df.shape}")
    print(f"Validation set (normal only): {val_df.shape}")
    print(f"Test set (mixed): {test_df.shape}")
    print(f"Test set anomaly rate: {test_df['is_anomaly'].mean()*100:.1f}%")
    
    # Prepare features
    X_train = train_df[sensor_cols]
    X_val = val_df[sensor_cols]
    X_test = test_df[sensor_cols]
    y_test = test_df['is_anomaly']
    
    # Build and train autoencoder
    print("\n5. Building autoencoder...")
    detector = AnomalyDetector(
        input_dim=len(sensor_cols),
        encoding_dim=5,
        hidden_layers=[32, 16]
    )
    
    print("\n6. Training autoencoder...")
    history = detector.fit(X_train, epochs=50, batch_size=32, validation_split=0.2)
    
    # Detect anomalies
    print("\n7. Detecting anomalies...")
    anomalies, reconstruction_errors = detector.predict(X_test)
    
    # Calculate anomaly scores
    anomaly_scores = calculate_anomaly_score(reconstruction_errors, detector.threshold)
    
    # Evaluation
    print("\n8. Evaluating performance...")
    
    # Check if we have both classes in test set
    unique_actual = np.unique(y_test)
    print(f"Test set contains classes: {unique_actual}")
    print(f"Predictions contain classes: {np.unique(anomalies)}")
    
    if len(np.unique(anomalies)) > 1:
        print("\nClassification Report:")
        print(classification_report(y_test, anomalies, target_names=['Normal', 'Anomaly'], labels=[0, 1]))
    else:
        print(f"\nNote: All samples predicted as class {anomalies[0]}")
        print("This may indicate threshold needs adjustment")
        
        # Try different thresholds
        for multiplier in [0.8, 0.6, 0.4]:
            adjusted_threshold = detector.threshold * multiplier
            anomalies_adjusted = (reconstruction_errors > adjusted_threshold).astype(int)
            if len(np.unique(anomalies_adjusted)) > 1:
                print(f"\nClassification Report (threshold * {multiplier}):")
                print(classification_report(y_test, anomalies_adjusted, target_names=['Normal', 'Anomaly'], labels=[0, 1]))
                anomalies = anomalies_adjusted
                break
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, anomalies)
    print(cm)
    
    # ROC-AUC
    auc = roc_auc_score(y_test, reconstruction_errors)
    print(f"\nROC-AUC Score: {auc:.4f}")
    
    # Statistics
    print("\n9. Reconstruction error statistics...")
    print(f"Threshold: {detector.threshold:.6f}")
    print(f"Mean error (normal): {reconstruction_errors[y_test==0].mean():.6f}")
    print(f"Mean error (anomaly): {reconstruction_errors[y_test==1].mean():.6f}")
    
    # Identify top anomalies
    print("\n10. Top anomalies detected...")
    top_anomaly_indices = np.argsort(reconstruction_errors)[-10:][::-1]
    print(f"\nTop 10 anomaly scores:")
    for idx in top_anomaly_indices:
        print(f"  Sample {idx}: Score = {anomaly_scores[idx]:.2f}, "
              f"Error = {reconstruction_errors[idx]:.6f}, "
              f"Actual = {'Anomaly' if y_test.iloc[idx] == 1 else 'Normal'}")
    
    # Save model
    print("\n11. Saving model...")
    import os
    os.makedirs('models', exist_ok=True)
    detector.save('models/fault_detector')
    
    print("\n" + "="*60)
    print("Pipeline complete!")
    print("="*60)


if __name__ == "__main__":
    main()
