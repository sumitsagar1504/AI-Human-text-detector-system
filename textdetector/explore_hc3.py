import pandas as pd

df = pd.read_csv("data/hc3/hc3_train.csv")

print("=== HC3 DATASET EXPLORATION ===")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 2 rows:")
print(df.head(2))
print("\nMissing values:")
print(df.isnull().sum())
print("\nData types:")
print(df.dtypes)
