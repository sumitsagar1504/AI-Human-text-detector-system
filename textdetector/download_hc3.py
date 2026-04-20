from datasets import load_dataset
import pandas as pd
import os

print("Downloading HC3 dataset...")
url = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/all.jsonl"
train_df = pd.read_json(url, lines=True)

print("Saving train split...")
# Ensure the path is correct relative to where the script is run
# The user said run it from inside textdetector folder
# mkdir -p textdetector/data/hc3 was run earlier
# So if run from textdetector, the path should be data/hc3/hc3_train.csv
if not os.path.exists("data/hc3"):
    os.makedirs("data/hc3", exist_ok=True)

train_df.to_csv("data/hc3/hc3_train.csv", index=False)

print("Dataset shape:", train_df.shape)
print("Columns:", train_df.columns.tolist())
print("Sample row:")
print(train_df.head(2))
print("HC3 download complete!")
