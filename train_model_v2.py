import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.preprocessing import OneHotEncoder


# -----------------------------
# Load data
# -----------------------------

train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")


# -----------------------------
# Time features
# -----------------------------

for df in [train, test]:
    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"] = df["trans_date_trans_time"].dt.month


# -----------------------------
# Frequency encoding
# -----------------------------

for column in ["merchant", "job"]:

    frequency = train[column].value_counts(normalize=True)

    train[column + "_freq"] = train[column].map(frequency)

    test[column + "_freq"] = (
        test[column].map(frequency).fillna(0)
    )


# -----------------------------
# Features
# -----------------------------

features = [
    "amt",
    "category",
    "gender",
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

X_train = train[features]
y_train = train["is_fraud"]

X_test = test[features]
y_test = test["is_fraud"]


# -----------------------------
# Encode category + gender
# -----------------------------

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoded_train = encoder.fit_transform(
    X_train[["category", "gender"]]
)

encoded_test = encoder.transform(
    X_test[["category", "gender"]]
)

encoded_columns = encoder.get_feature_names_out(
    ["category", "gender"]
)

encoded_train_df = pd.DataFrame(
    encoded_train,
    columns=encoded_columns,
    index=X_train.index
)

encoded_test_df = pd.DataFrame(
    encoded_test,
    columns=encoded_columns,
    index=X_test.index
)

X_train = X_train.drop(
    columns=["category", "gender"]
)

X_test = X_test.drop(
    columns=["category", "gender"]
)

X_train = pd.concat(
    [X_train, encoded_train_df],
    axis=1
)

X_test = pd.concat(
    [X_test, encoded_test_df],
    axis=1
)


# -----------------------------
# Train model
# -----------------------------

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training improved model...")

model.fit(X_train, y_train)

print("Training completed!")


# -----------------------------
# Evaluation
# -----------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- IMPROVED MODEL ---")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# -----------------------------
# Save improved model
# -----------------------------
model = joblib.load("fraud_model_v2.pkl")
encoder = joblib.load("encoder_v2.pkl")
print("\nImproved model saved!")