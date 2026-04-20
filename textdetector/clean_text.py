import pandas as pd
import re

print("Loading combined dataset...")
df = pd.read_csv("data/combined_dataset.csv")
print("Before cleaning:", df.shape)

def clean_text(text):
    text = str(text)
    text = re.sub(r'\s+', ' ', text)         # remove extra whitespace
    text = re.sub(r'http\S+', '', text)       # remove URLs
    text = re.sub(r'[^\x00-\x7F]+', ' ', text) # remove non-ASCII
    text = text.strip()
    return text

df['text'] = df['text'].apply(clean_text)

# Remove very short texts (less than 20 characters)
before = len(df)
df = df[df['text'].str.len() >= 20]
after = len(df)
print(f"Removed {before - after} very short texts")

# Remove duplicates
before = len(df)
df = df.drop_duplicates(subset=['text'])
after = len(df)
print(f"Removed {before - after} duplicate texts")

print("After cleaning:", df.shape)
print("Label distribution:")
print(df['label'].value_counts())

df.to_csv("data/cleaned_dataset.csv", index=False)
print("\nSaved to data/cleaned_dataset.csv")
print("\nSample texts:")
print(df[df['label']==0]['text'].iloc[0][:200])
print("---")
print(df[df['label']==1]['text'].iloc[0][:200])
