import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle
import os

print("Loading features...")
df = pd.read_csv("data/features_basic.csv")
print("Shape:", df.shape)

# Select only numeric feature columns
feature_cols = [
    'num_sentences', 'num_words', 'num_chars',
    'avg_word_len', 'avg_sent_len', 'sent_len_variance',
    'stopword_ratio', 'punct_density', 'unique_word_ratio',
    'flesch_reading_ease', 'gunning_fog',
    'word_entropy', 'char_entropy'
]

X = df[feature_cols].fillna(0)
y = df['label']

print("Features shape:", X.shape)
print("Label distribution:")
print(y.value_counts())

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ensure data directory exists
if not os.path.exists("data"):
    os.makedirs("data")

# Save splits
with open("data/train_test_split.pkl", "wb") as f:
    pickle.dump((X_train, X_test, y_train, y_test,
                 X_train_scaled, X_test_scaled,
                 scaler, feature_cols), f)

print("\nTrain/test split saved to data/train_test_split.pkl")
print("Ready for model training!")
