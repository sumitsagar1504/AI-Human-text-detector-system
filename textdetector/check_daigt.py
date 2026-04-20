import pandas as pd
import os

print("Checking DAIGT dataset...")
# Adjust path for running from textdetector folder
file_path = "data/daigt/train_v2_drcat_02.csv"

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Label distribution:")
    print(df['label'].value_counts())
    print("Sample row:")
    print(df.head(2))
    print("DAIGT check complete!")
else:
    print(f"Error: {file_path} not found.")
    # List files in the directory to debug
    print("Files in data/daigt:")
    print(os.listdir("data/daigt"))
