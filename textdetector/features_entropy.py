import pandas as pd
import numpy as np
from collections import Counter
from nltk.tokenize import word_tokenize

print("Loading basic features...")
df = pd.read_csv("data/features_basic.csv")
print("Rows:", len(df))

def compute_entropy(text):
    text = str(text).lower()
    words = word_tokenize(text)
    if len(words) == 0:
        return 0
    counts = Counter(words)
    total = len(words)
    probs = [count/total for count in counts.values()]
    entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    return entropy

def compute_char_entropy(text):
    text = str(text).lower()
    if len(text) == 0:
        return 0
    counts = Counter(text)
    total = len(text)
    probs = [count/total for count in counts.values()]
    entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    return entropy

print("Computing entropy features (1-2 minutes)...")
df['word_entropy'] = df['text'].apply(compute_entropy)
df['char_entropy'] = df['text'].apply(compute_char_entropy)

print("Done!")
print("\nAverage entropy by label (0=Human, 1=AI):")
# Filter for numeric columns for mean calculation
print(df.groupby('label')[['word_entropy', 'char_entropy']].mean().round(4))

df.to_csv("data/features_basic.csv", index=False)
print("\nUpdated features_basic.csv with entropy columns")
