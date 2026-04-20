import pandas as pd
import nltk
import textstat
import re
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
import numpy as np

print("Loading dataset...")
df = pd.read_csv("data/cleaned_dataset.csv")

# Use a sample of 20000 rows to keep it fast
df = df.sample(n=20000, random_state=42).reset_index(drop=True)
print("Working with sample of:", len(df), "rows")

stop_words = set(stopwords.words('english'))

def extract_basic_features(text):
    text = str(text)
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    words_only = [w for w in words if w.isalpha()]
    
    num_sentences = len(sentences)
    num_words = len(words_only)
    num_chars = len(text)
    
    avg_word_len = np.mean([len(w) for w in words_only]) if words_only else 0
    avg_sent_len = num_words / num_sentences if num_sentences > 0 else 0
    
    # Sentence length variance (burstiness)
    sent_lengths = [len(word_tokenize(s)) for s in sentences]
    sent_len_variance = np.var(sent_lengths) if len(sent_lengths) > 1 else 0
    
    # Stopword ratio
    stopword_count = sum(1 for w in words_only if w in stop_words)
    stopword_ratio = stopword_count / num_words if num_words > 0 else 0
    
    # Punctuation density
    punct_count = sum(1 for c in text if c in '.,!?;:')
    punct_density = punct_count / num_chars if num_chars > 0 else 0
    
    # Unique word ratio (vocabulary richness)
    unique_ratio = len(set(words_only)) / num_words if num_words > 0 else 0
    
    # Readability scores
    flesch = textstat.flesch_reading_ease(text)
    gunning = textstat.gunning_fog(text)
    
    return {
        'num_sentences': num_sentences,
        'num_words': num_words,
        'num_chars': num_chars,
        'avg_word_len': avg_word_len,
        'avg_sent_len': avg_sent_len,
        'sent_len_variance': sent_len_variance,
        'stopword_ratio': stopword_ratio,
        'punct_density': punct_density,
        'unique_word_ratio': unique_ratio,
        'flesch_reading_ease': flesch,
        'gunning_fog': gunning
    }

print("Extracting basic features (this may take 2-3 minutes)...")
features = df['text'].apply(extract_basic_features)
features_df = pd.DataFrame(features.tolist())

# Add label
features_df['label'] = df['label'].values
features_df['text'] = df['text'].values

print("Features extracted:", features_df.shape)
print("\nFeature columns:", [c for c in features_df.columns if c not in ['label', 'text']])
print("\nAverage values by label:")
numeric_cols = [c for c in features_df.columns if c not in ['label', 'text']]
# Filter for numeric columns for mean calculation
print(features_df.groupby('label')[numeric_cols].mean().round(3))

features_df.to_csv("data/features_basic.csv", index=False)
print("\nSaved to data/features_basic.csv")
