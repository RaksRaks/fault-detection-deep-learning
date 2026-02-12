# Fault Detection Using Deep Learning

An unsupervised deep learning solution for detecting anomalies and faults in power system operations using autoencoders.

## Overview

This project implements an autoencoder-based anomaly detection system that learns normal operational patterns from sensor data and identifies deviations that may indicate faults or abnormal behavior. The unsupervised approach enables detection of novel fault types without requiring labeled failure data.

## Problem Statement

Power systems generate continuous streams of sensor data during operation. Detecting abnormal patterns early is critical for preventing failures and maintaining system reliability. This project uses deep learning to automatically identify unusual operational patterns that may indicate developing faults.

## Key Features

- Unsupervised anomaly detection using autoencoders
- Real-time fault detection capability
- Automatic threshold determination
- Anomaly scoring and ranking
- Visualization of normal vs. abnormal patterns
- Low-dimensional representation learning

## Technical Stack

- Python 3.8+
- TensorFlow/Keras for deep learning
- Pandas, NumPy for data manipulation
- Scikit-learn for preprocessing
- Matplotlib, Seaborn for visualization

## Project Structure

```
Fault_Detection_Deep_Learning/
├── data/                   # Dataset storage
├── notebooks/              # Jupyter notebooks
├── src/                    # Source code
│   ├── data_processing.py
│   ├── autoencoder.py
│   ├── evaluation.py
│   └── visualization.py
├── models/                 # Saved model files
├── results/                # Detection results
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Prepare sensor data in the data/ folder
2. Train the autoencoder on normal operation data:
   ```bash
   python src/autoencoder.py
   ```
3. Detect anomalies in new data:
   ```bash
   python src/evaluation.py
   ```
4. Visualize results:
   ```bash
   python src/visualization.py
   ```

## Model Architecture

The autoencoder consists of:
- Encoder: Compresses input to low-dimensional representation
- Bottleneck: Captures essential patterns
- Decoder: Reconstructs input from compressed representation

Anomalies are detected based on reconstruction error.

## Performance Metrics

- Reconstruction error distribution
- Precision and recall at various thresholds
- ROC-AUC score
- Detection latency

## Results

The autoencoder successfully learns normal operational patterns and detects anomalies with high precision. The model identifies subtle deviations that may indicate early-stage faults.

## Business Impact

Automated fault detection enables:
- Early identification of abnormal patterns
- Reduced false alarms compared to rule-based systems
- Detection of novel fault types
- Improved system monitoring efficiency
- Faster response to developing issues

## Future Enhancements

- Real-time streaming detection
- Multi-sensor fusion
- Fault type classification
- Integration with SCADA systems
- Automated alert generation

## License

MIT License
