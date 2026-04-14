# AI-Powered Predictive Maintenance System for IoT Devices

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📌 Project Overview
An industry-level predictive maintenance solution designed to predict equipment failure before it happens. By analyzing real-time IoT sensor data (Temperature, Vibration, Pressure, RPM), this system identifies degradation patterns and alerts maintenance teams, reducing downtime and operational costs.

### 🏭 Real-World Use Cases
*   **Manufacturing**: Monitoring CNC machines and robotic arms.
*   **Aviation**: Predicting turbofan engine health (inspired by NASA datasets).
*   **Energy**: Monitoring wind turbine bearings and gearbox health.

---

## 🛠 Tech Stack
*   **Language**: Python
*   **Data Handling**: Pandas, NumPy
*   **Machine Learning**: Scikit-Learn (Random Forest, StandardScaler)
*   **Visualization**: Matplotlib, Seaborn
*   **Model Persistence**: Joblib

---

## 📐 System Architecture
The system follows a modular pipeline:
1.  **Data Generation**: Simulates realistic sensor degradation across multiple machine units.
2.  **Feature Engineering**: Calculates rolling statistics (mean, std) to capture temporal trends.
3.  **Preprocessing**: Normalizes sensor readings for model stability.
4.  **Modeling**: Trains a Random Forest Classifier to distinguish between "Healthy" and "Imminent Failure" states.
5.  **Alerting**: Simulates a real-time alert system based on the latest sensor readings.

```mermaid
graph TD
    A[IoT Sensors] --> B[Data Generator]
    B --> C[Feature Engineering]
    C --> D[Standardization]
    D --> E[Random Forest Classifier]
    E --> F[Performance Evaluation]
    E --> G[Alert System]
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python installed. Then, install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
Executes data generation, training, and evaluation in one command:
```bash
python main.py
```

### 4. Interactive Live Monitoring
Watch the AI process a streaming simulation of machine sensors:
```bash
python src/live_simulation.py
```

---

## 📊 Results & Visualization
The model achieves high precision in identifying failure states (~98% accuracy on synthetic data).

### Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

### Sensor Degradation Trends
![Sensor Trends](images/sensor_trends_m1.png)

### Feature Importance
The model identifies which sensors are most indicative of failure:
![Feature Importance](images/feature_importance.png)

---

## 📂 Project Structure
```text
AI-Predictive-Maintenance-IoT/
│
├── data/               # Raw and processed datasets
├── src/                # Modular source code
│   ├── data_generator.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model.py
│   └── evaluate.py
│
├── models/             # Saved joblib models/scalers
├── outputs/            # Evaluation results & metrics
├── images/             # Visualization plots
├── main.py             # Pipeline Orchestrator
└── README.md           # Documentation
```

---

## 👩‍🔬 Career Profile
**Portfolio Item Summary**: Designed and implemented an end-to-end Machine Learning pipeline for Industrial IoT. Mastered time-series feature engineering and multi-sensor data fusion to build a robust failure prediction system.

---
**Disclaimer**: This project uses a synthetic dataset simulation for demonstration purposes. In a production environment, this would be replaced by real MQTT/AMQP sensor streams.
