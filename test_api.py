import pandas as pd
import requests

test = pd.read_csv("dataset/test.csv")

# Pick 5 legitimate and 5 fraud transactions
samples = pd.concat([
    test[test["is_fraud"] == 0].head(5),
    test[test["is_fraud"] == 1].head(5)
])

for _, row in samples.iterrows():

    transaction = {
        "amt": float(row["amt"]),
        "category": row["category"],
        "gender": row["gender"],
        "city_pop": int(row["city_pop"]),
        "lat": float(row["lat"]),
        "long": float(row["long"]),
        "merch_lat": float(row["merch_lat"]),
        "merch_long": float(row["merch_long"]),
        "hour": pd.to_datetime(row["trans_date_trans_time"]).hour,
        "day_of_week": pd.to_datetime(row["trans_date_trans_time"]).dayofweek,
        "month": pd.to_datetime(row["trans_date_trans_time"]).month,
        "merchant": row["merchant"],
        "job": row["job"]
    }

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=transaction
    )

    result = response.json()

    actual = "Fraud" if row["is_fraud"] == 1 else "Legitimate"

    if actual == "Fraud" and result["prediction"] == "Fraud":
        print("\n--- CORRECT FRAUD CASE ---")
        print(transaction)
        print("API RESULT:", result)
    else:
        print(
            f"Actual: {actual} | "
            f"Predicted: {result['prediction']} | "
            f"Probability: {result['fraud_probability']}"
        )