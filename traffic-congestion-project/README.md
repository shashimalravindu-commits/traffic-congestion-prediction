# 🚗 Traffic Congestion Prediction System

## Project Overview

This project predicts traffic congestion levels using Machine Learning and NetLogo simulation data. An Agent-Based Simulation (ABS) was developed in NetLogo to generate traffic scenarios. The simulation data was exported as a CSV dataset, which was then used to train a Random Forest Machine Learning model. A Streamlit web application was developed to allow users to predict traffic congestion based on traffic parameters.

---

## Technologies Used

- Python 3
- NetLogo 7.0.4
- Streamlit
- Scikit-learn
- Pandas
- Joblib

---

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Dataset Size: 203 Records
- Prediction Classes:
  - Low
  - Medium
  - High
- Model Accuracy: 80.49%

---

## Project Structure

```
traffic-congestion-project/
│
├── app.py                    # Streamlit application
├── app_backup.py             # Backup of the Streamlit application
├── train_model.py            # Machine Learning training script
├── traffic_data.csv          # Dataset generated from NetLogo
├── traffic_model.pkl         # Trained Random Forest model
├── label_encoder.pkl         # Label encoder
├── feature_columns.pkl       # Feature names
├── requirements.txt          # Required Python libraries
└── README.md                 # Project documentation
```

---

## Input Parameters

The application accepts the following inputs:

- Number of Cars
- Acceleration
- Deceleration
- Maximum Patience

---

## Output

The system predicts one of the following traffic congestion levels:

- Low Congestion
- Medium Congestion
- High Congestion

---

## Installation

### 1. Clone or Download the Project

Place all project files inside a single folder.

### 2. Install Required Libraries

```bash
pip install -r requirements.txt
```

or install manually:

```bash
pip install streamlit pandas scikit-learn joblib
```

---

## Run the Application

Open a terminal inside the project folder and execute:

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## Model Training

To retrain the Machine Learning model:

```bash
python train_model.py
```

This will generate:

- traffic_model.pkl
- label_encoder.pkl
- feature_columns.pkl

---

## Dataset

The dataset was generated using a customized NetLogo Traffic Two-Lane simulation.

Features used:

- Number of Cars
- Acceleration
- Deceleration
- Maximum Patience

Target Variable:

- Congestion Level

---

## Future Improvements

- Increase dataset size for better prediction accuracy.
- Improve class balance for Low congestion samples.
- Add real-time traffic data integration.
- Compare additional Machine Learning algorithms.

## Author

**Ravindu Shashimal**

Faculty of Computing

Department of Information Systems

---

## Course Module

Complex Systems & Agent Technology

---