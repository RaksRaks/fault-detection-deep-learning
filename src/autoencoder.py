"""
Autoencoder model for anomaly detection in power systems.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
import joblib


class AnomalyDetector:
    """Autoencoder-based anomaly detector."""
    
    def __init__(self, input_dim, encoding_dim=32, hidden_layers=[64, 32]):
        """
        Initialize the autoencoder.
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of the encoded representation
            hidden_layers: List of hidden layer sizes
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_layers = hidden_layers
        self.model = None
        self.encoder = None
        self.scaler = StandardScaler()
        self.threshold = None
        
        self._build_model()
    
    def _build_model(self):
        """Build the autoencoder architecture."""
        # Input layer
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        encoded = input_layer
        for units in self.hidden_layers:
            encoded = layers.Dense(units, activation='relu')(encoded)
            encoded = layers.Dropout(0.2)(encoded)
        
        # Bottleneck
        encoded = layers.Dense(self.encoding_dim, activation='relu', name='encoding')(encoded)
        
        # Decoder
        decoded = encoded
        for units in reversed(self.hidden_layers):
            decoded = layers.Dense(units, activation='relu')(decoded)
            decoded = layers.Dropout(0.2)(decoded)
        
        # Output layer
        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)
        
        # Create models
        self.model = keras.Model(input_layer, decoded, name='autoencoder')
        self.encoder = keras.Model(input_layer, encoded, name='encoder')
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse'
        )
    
    def fit(self, X_train, epochs=50, batch_size=32, validation_split=0.2):
        """
        Train the autoencoder on normal data.
        
        Args:
            X_train: Training data (normal operation only)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data for validation
        """
        # Scale the data
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Early stopping callback
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train the model
        print("Training autoencoder...")
        history = self.model.fit(
            X_train_scaled, X_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Calculate reconstruction error threshold
        train_predictions = self.model.predict(X_train_scaled)
        train_errors = np.mean(np.square(X_train_scaled - train_predictions), axis=1)
        self.threshold = np.percentile(train_errors, 95)
        
        print(f"Training complete. Anomaly threshold: {self.threshold:.6f}")
        
        return history
    
    def predict(self, X):
        """
        Detect anomalies in new data.
        
        Args:
            X: Input data
            
        Returns:
            Tuple of (anomaly_labels, reconstruction_errors)
        """
        # Scale the data
        X_scaled = self.scaler.transform(X)
        
        # Get reconstructions
        reconstructions = self.model.predict(X_scaled)
        
        # Calculate reconstruction errors
        reconstruction_errors = np.mean(np.square(X_scaled - reconstructions), axis=1)
        
        # Identify anomalies
        anomalies = (reconstruction_errors > self.threshold).astype(int)
        
        return anomalies, reconstruction_errors
    
    def get_encoded_representation(self, X):
        """
        Get the encoded representation of the data.
        
        Args:
            X: Input data
            
        Returns:
            Encoded representation
        """
        X_scaled = self.scaler.transform(X)
        encoded = self.encoder.predict(X_scaled)
        return encoded
    
    def save(self, filepath):
        """Save the model to disk."""
        # Save Keras model
        self.model.save(f"{filepath}_model.h5")
        self.encoder.save(f"{filepath}_encoder.h5")
        
        # Save other components
        model_data = {
            'scaler': self.scaler,
            'threshold': self.threshold,
            'input_dim': self.input_dim,
            'encoding_dim': self.encoding_dim,
            'hidden_layers': self.hidden_layers
        }
        joblib.dump(model_data, f"{filepath}_data.pkl")
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load a saved model from disk."""
        # Load model data
        model_data = joblib.load(f"{filepath}_data.pkl")
        
        # Create instance
        detector = cls(
            input_dim=model_data['input_dim'],
            encoding_dim=model_data['encoding_dim'],
            hidden_layers=model_data['hidden_layers']
        )
        
        # Load Keras models
        detector.model = keras.models.load_model(f"{filepath}_model.h5")
        detector.encoder = keras.models.load_model(f"{filepath}_encoder.h5")
        
        # Restore other components
        detector.scaler = model_data['scaler']
        detector.threshold = model_data['threshold']
        
        print(f"Model loaded from {filepath}")
        return detector


def calculate_anomaly_score(reconstruction_errors, threshold):
    """
    Calculate normalized anomaly scores.
    
    Args:
        reconstruction_errors: Array of reconstruction errors
        threshold: Anomaly threshold
        
    Returns:
        Array of anomaly scores (0-1 scale)
    """
    scores = reconstruction_errors / threshold
    scores = np.clip(scores, 0, 2)
    return scores


if __name__ == "__main__":
    print("Autoencoder module loaded successfully")
    print("Available classes:")
    print("  - AnomalyDetector")
    print("\nAvailable functions:")
    print("  - calculate_anomaly_score()")
