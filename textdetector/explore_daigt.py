import pandas as pd

df = pd.read_csv("data/daigt/train_v2_drcat_02.csv")

print("=== DAIGT DATASET EXPLORATION ===")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 2 rows:")
print(df.head(2))
print("\nMissing values:")
print(df.isnull().sum())
print("\nLabel distribution (0=Human, 1=AI):")
print(df['label'].value_counts())
print("\nData types:")
print(df.dtypes)
