from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for real-time credit card fraud prediction",
    version="2.0"
)

model = joblib.load("fraud_model_v2.pkl")
encoder = joblib.load("encoder_v2.pkl")

merchant_frequency = joblib.load("merchant_frequency.pkl")
job_frequency = joblib.load("job_frequency.pkl")


class Transaction(BaseModel):
    amt: float
    category: str
    gender: str
    city_pop: int
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    hour: int
    day_of_week: int
    month: int
    merchant: str
    job: str


@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Detection API is running"
    }


@app.post("/predict")
def predict(transaction: Transaction):

    data = pd.DataFrame([transaction.model_dump()])

    # Frequency encoding

    data["merchant_freq"] = (
        data["merchant"].map(merchant_frequency).fillna(0)
    )

    data["job_freq"] = (
        data["job"].map(job_frequency).fillna(0)
    )

    data = data.drop(columns=["merchant", "job"])

    # Encode category and gender
    encoded = encoder.transform(
        data[["category", "gender"]]
    )

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(
            ["category", "gender"]
        )
    )

    data = data.drop(columns=["category", "gender"])

    data = pd.concat(
        [
            data.reset_index(drop=True),
            encoded_df.reset_index(drop=True)
        ],
        axis=1
    )

    # Prediction
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    return {
        "prediction": "Fraud" if prediction == 1 else "Legitimate",
        "fraud_probability": round(float(probability), 4)
    }