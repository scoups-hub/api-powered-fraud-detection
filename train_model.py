import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import joblib

# Load data
train = pd.read_csv("dataset/train.csv")

# Time features
train["trans_date_trans_time"] = pd.to_datetime(train["trans_date_trans_time"])
train["hour"] = train["trans_date_trans_time"].dt.hour
train["day_of_week"] = train["trans_date_trans_time"].dt.dayofweek
train["month"] = train["trans_date_trans_time"].dt.month

features = [
    "amt", "category", "gender", "city_pop",
    "lat", "long", "merch_lat", "merch_long",
    "hour", "day_of_week", "month"
]

X = train[features]
y = train["is_fraud"]

# Encode categorical features
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoded = encoder.fit_transform(X[["category", "gender"]])

encoded_columns = encoder.get_feature_names_out(
    ["category", "gender"]
)

encoded_df = pd.DataFrame(
    encoded,
    columns=encoded_columns,
    index=X.index
)

X = X.drop(columns=["category", "gender"])
X = pd.concat([X, encoded_df], axis=1)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training model...")

model.fit(X, y)

print("Model training completed!")

# Load test data
test = pd.read_csv("dataset/test.csv")

# Extract time features
test["trans_date_trans_time"] = pd.to_datetime(test["trans_date_trans_time"])
test["hour"] = test["trans_date_trans_time"].dt.hour
test["day_of_week"] = test["trans_date_trans_time"].dt.dayofweek
test["month"] = test["trans_date_trans_time"].dt.month

X_test = test[features]
y_test = test["is_fraud"]

# Encode test categorical features using the SAME encoder
encoded_test = encoder.transform(X_test[["category", "gender"]])

encoded_test_df = pd.DataFrame(
    encoded_test,
    columns=encoder.get_feature_names_out(["category", "gender"]),
    index=X_test.index
)

X_test = X_test.drop(columns=["category", "gender"])
X_test = pd.concat([X_test, encoded_test_df], axis=1)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n--- MODEL EVALUATION ---")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Save model and encoder
joblib.dump(model, "fraud_model.pkl")
joblib.dump(encoder, "encoder.pkl")

print("\nModel saved as fraud_model.pkl")
print("Encoder saved as encoder.pkl")