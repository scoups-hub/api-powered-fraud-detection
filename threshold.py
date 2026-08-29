import pandas as pd
import joblib

from sklearn.metrics import precision_score, recall_score, f1_score


# Load model
model = joblib.load("fraud_model_v2.pkl")

# Load test data
test = pd.read_csv("dataset/test.csv")

# Time features
test["trans_date_trans_time"] = pd.to_datetime(
    test["trans_date_trans_time"]
)
test["hour"] = test["trans_date_trans_time"].dt.hour
test["day_of_week"] = test["trans_date_trans_time"].dt.dayofweek
test["month"] = test["trans_date_trans_time"].dt.month

# Frequency encoding using TRAIN data
train = pd.read_csv("dataset/train.csv")

merchant_frequency = train["merchant"].value_counts(normalize=True)
job_frequency = train["job"].value_counts(normalize=True)

test["merchant_freq"] = (
    test["merchant"].map(merchant_frequency).fillna(0)
)

test["job_freq"] = (
    test["job"].map(job_frequency).fillna(0)
)

features = [
    "amt",
    "city_pop",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "hour",
    "day_of_week",
    "month",
    "merchant_freq",
    "job_freq"
]

X_test = test[features]

# Load encoder
encoder = joblib.load("encoder_v2.pkl")

encoded = encoder.transform(
    test[["category", "gender"]]
)

encoded_df = pd.DataFrame(
    encoded,
    columns=encoder.get_feature_names_out(
        ["category", "gender"]
    ),
    index=test.index
)

X_test = pd.concat(
    [X_test, encoded_df],
    axis=1
)

y_test = test["is_fraud"]

# Get fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Test different thresholds
thresholds = [0.50, 0.30, 0.20, 0.10, 0.05]

print("\n--- THRESHOLD ANALYSIS ---")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")