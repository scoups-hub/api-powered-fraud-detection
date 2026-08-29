import pandas as pd

test = pd.read_csv("dataset/test.csv")

# One legitimate transaction
legit = test[test["is_fraud"] == 0].iloc[0]

# One fraudulent transaction
fraud = test[test["is_fraud"] == 1].iloc[0]

print("LEGITIMATE TRANSACTION:")
print(legit)

print("\nFRAUDULENT TRANSACTION:")
print(fraud)