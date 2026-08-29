# API-Powered Real-Time Credit Card Fraud Detection System

## Overview

This project is a machine learning-based credit card fraud detection system integrated with a FastAPI REST API.

The system accepts transaction details through an API and returns a fraud prediction along with the estimated fraud probability.

## Features

- Real-time fraud prediction through REST API
- Machine learning-based fraud detection
- Fraud probability score
- Transaction feature preprocessing
- Categorical feature encoding
- Input validation using FastAPI/Pydantic
- Swagger API documentation
- Optimized prediction pipeline
- Model evaluation using Precision, Recall, F1 Score and ROC-AUC

## Technologies Used

- Python
- Scikit-learn
- FastAPI
- Pydantic
- Pandas
- NumPy
- Joblib
- Uvicorn

## Machine Learning Model

The model was trained using a simulated credit card transaction dataset containing approximately 1.85 million transactions.

The final model achieved:

- Accuracy: 99.84%
- Precision: 84.27%
- Recall: 72.91%
- F1 Score: 78.18%
- ROC-AUC: 98.32%

A probability threshold of 0.5 is used for the final fraud classification.

## API

### Endpoint

`POST /predict`

The API accepts transaction information and returns:

```json
{
  "prediction": "Legitimate",
  "fraud_probability": 0.03
}