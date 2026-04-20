import pandas as pd

df = pd.read_csv("data/features_basic.csv")

print("=== FEATURE VERIFICATION ===")
print("Shape:", df.shape)
print("\nAll columns:")
for col in df.columns:
    print(f"  - {col}")

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nFull summary by label:")
numeric_cols = [c for c in df.columns if c not in ['label', 'text']]
summary = df.groupby('label')[numeric_cols].mean().round(3)
summary.index = ['Human (0)', 'AI (1)']
print(summary.T)

print("\nTotal features ready:", len(numeric_cols))
print("\nPhase 3 Complete! Features are ready for model training.")
