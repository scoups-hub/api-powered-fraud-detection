import pandas as pd
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    "amt", "category", "gender", "city_pop",
    "lat", "long", "merch_lat", "merch_long",
    "hour", "day_of_week", "month"
]

def prepare_data(df, encoder=None):
    df = df.copy()

    # Time features
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"] = df["trans_date_trans_time"].dt.month

    X = df[FEATURES]
    y = df["is_fraud"]

    # Fit encoder only on training data
    if encoder is None:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
        encoded = encoder.fit_transform(X[["category", "gender"]])
    else:
        encoded = encoder.transform(X[["category", "gender"]])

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

    return X, y, encoder


# Load datasets
train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")

# Prepare both datasets
X_train, y_train, encoder = prepare_data(train)
X_test, y_test, _ = prepare_data(test, encoder)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining fraud distribution:")
print(y_train.value_counts())

print("\nTesting fraud distribution:")
print(y_test.value_counts())