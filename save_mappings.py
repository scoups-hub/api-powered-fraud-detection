import pandas as pd
import joblib

train = pd.read_csv("dataset/train.csv")

merchant_frequency = train["merchant"].value_counts(normalize=True)
job_frequency = train["job"].value_counts(normalize=True)

joblib.dump(merchant_frequency, "merchant_frequency.pkl")
joblib.dump(job_frequency, "job_frequency.pkl")

print("Frequency mappings saved!")