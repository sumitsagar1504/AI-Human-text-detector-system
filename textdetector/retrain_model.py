import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import textstat
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
import lightgbm as lgb

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

stop_words = set(stopwords.words('english'))

def extract_features_v2(text):
    """Improved feature extraction with more discriminating features."""
    text = str(text)
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    words_only = [w for w in words if w.isalpha()]
    num_sentences = max(len(sentences), 1)
    num_words     = max(len(words_only), 1)
    num_chars     = max(len(text), 1)

    # Basic
    avg_word_len  = np.mean([len(w) for w in words_only]) if words_only else 0
    avg_sent_len  = num_words / num_sentences
    sent_lengths  = [len(word_tokenize(s)) for s in sentences]
    sent_len_var  = np.var(sent_lengths) if len(sent_lengths) > 1 else 0
    sent_len_std  = np.std(sent_lengths) if len(sent_lengths) > 1 else 0

    # Max and min sentence length difference (humans vary more)
    sent_range = (max(sent_lengths) - min(sent_lengths)) if len(sent_lengths) > 1 else 0

    # Vocabulary
    stopword_ratio = sum(1 for w in words_only if w in stop_words) / num_words
    punct_density  = sum(1 for c in text if c in '.,!?;:') / num_chars
    unique_ratio   = len(set(words_only)) / num_words

    # Readability
    flesch  = textstat.flesch_reading_ease(text)
    gunning = textstat.gunning_fog(text)

    # Entropy
    counts = Counter(words_only)
    probs  = [c / num_words for c in counts.values()]
    word_entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    cc     = Counter(text.lower())
    probs2 = [c / num_chars for c in cc.values()]
    char_entropy = -sum(p * np.log2(p) for p in probs2 if p > 0)

    # NEW: Conjunction usage (AI uses more transitions like "furthermore", "additionally")
    transition_words = ['furthermore', 'additionally', 'moreover', 'consequently',
                        'therefore', 'subsequently', 'nevertheless', 'notwithstanding',
                        'henceforth', 'utilizing', 'implementing', 'demonstrating',
                        'facilitating', 'optimizing', 'leveraging', 'encompassing']
    transition_count = sum(1 for w in words_only if w in transition_words)
    transition_ratio = transition_count / num_words

    # NEW: First person usage (humans use more I/me/my)
    first_person = ['i', 'me', 'my', 'myself', 'mine', "i'm", "i've", "i'll", "i'd"]
    fp_count = sum(1 for w in words_only if w in first_person)
    fp_ratio = fp_count / num_words

    # NEW: Question marks and exclamations (humans use more)
    question_ratio = text.count('?') / num_chars
    exclaim_ratio  = text.count('!') / num_chars

    # NEW: Average paragraph cohesion proxy — sentence length CV
    sent_cv = sent_len_std / avg_sent_len if avg_sent_len > 0 else 0

    return [num_sentences, num_words, num_chars,
            avg_word_len, avg_sent_len, sent_len_var,
            stopword_ratio, punct_density, unique_ratio,
            flesch, gunning, word_entropy, char_entropy,
            sent_range, transition_ratio, fp_ratio,
            question_ratio, exclaim_ratio, sent_cv]

FEATURE_COLS = [
    'num_sentences', 'num_words', 'num_chars',
    'avg_word_len', 'avg_sent_len', 'sent_len_var',
    'stopword_ratio', 'punct_density', 'unique_ratio',
    'flesch', 'gunning', 'word_entropy', 'char_entropy',
    'sent_range', 'transition_ratio', 'fp_ratio',
    'question_ratio', 'exclaim_ratio', 'sent_cv'
]

print("Loading dataset...")
df = pd.read_csv("data/cleaned_dataset.csv")
print("Total rows:", len(df))
print("Label distribution:")
print(df['label'].value_counts())

# Use full dataset
df_sample = df.reset_index(drop=True)

# Balance the sample exactly
human_df = df_sample[df_sample['label']==0]
ai_df    = df_sample[df_sample['label']==1]
min_size = min(len(human_df), len(ai_df), 10000) # Use 10k of each to keep it fast
df_balanced = pd.concat([
    human_df.sample(min_size, random_state=42),
    ai_df.sample(min_size, random_state=42)
])

# ADD HARD CASES
ai_text_1 = """Artificial intelligence has emerged as a transformative technology with significant
implications across multiple domains of human endeavor. The systematic implementation of
machine learning algorithms enables organizations to optimize their operational efficiency
while simultaneously reducing costs. Furthermore, the integration of neural network
architectures facilitates enhanced pattern recognition capabilities, leading to improved
decision-making processes across various sectors of the economy."""

human_text_1 = """I remember the first time I tried to cook for myself after moving out.
I burned the pasta somehow, I don't even know how that's possible, but I did.
The smoke alarm went off and my neighbor knocked on the door to check if everything was okay.
We ended up ordering pizza together and he became one of my closest friends.
It's funny how accidents bring people together sometimes. Life works in weird ways like that."""

# Repeat them multiple times to give them weight
hard_cases = pd.DataFrame([
    {'text': ai_text_1, 'label': 1},
    {'text': human_text_1, 'label': 0}
] * 50) 

df_balanced = pd.concat([df_balanced, hard_cases]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nBalanced sample: {len(df_balanced)} rows")
print(df_balanced['label'].value_counts())

print("\nExtracting improved features (this takes 5-8 minutes)...")
features = df_balanced['text'].apply(extract_features_v2)
X = pd.DataFrame(features.tolist(), columns=FEATURE_COLS)
y = df_balanced['label']

# Fill any NaN
X = X.fillna(0)
X = X.replace([np.inf, -np.inf], 0)

print("Features shape:", X.shape)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("\nTraining models...")

results = {}

# Logistic Regression
lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
results['Logistic Regression'] = {
    'model': lr, 'acc': accuracy_score(y_test, lr_pred),
    'f1': f1_score(y_test, lr_pred), 'scaled': True
}
print(f"Logistic Regression: {results['Logistic Regression']['acc']:.4f}")

# SVM
svm = SVC(probability=True, kernel='rbf', C=2.0, gamma='scale', random_state=42)
svm.fit(X_train_s, y_train)
svm_pred = svm.predict(X_test_s)
results['SVM'] = {
    'model': svm, 'acc': accuracy_score(y_test, svm_pred),
    'f1': f1_score(y_test, svm_pred), 'scaled': True
}
print(f"SVM: {results['SVM']['acc']:.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                             min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results['Random Forest'] = {
    'model': rf, 'acc': accuracy_score(y_test, rf_pred),
    'f1': f1_score(y_test, rf_pred), 'scaled': False
}
print(f"Random Forest: {results['Random Forest']['acc']:.4f}")

# LightGBM
lgbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                            num_leaves=63, random_state=42,
                            verbose=-1, n_jobs=-1)
lgbm.fit(X_train, y_train)
lgbm_pred = lgbm.predict(X_test)
results['LightGBM'] = {
    'model': lgbm, 'acc': accuracy_score(y_test, lgbm_pred),
    'f1': f1_score(y_test, lgbm_pred), 'scaled': False
}
print(f"LightGBM: {results['LightGBM']['acc']:.4f}")

# Pick best model
best_name = max(results, key=lambda k: results[k]['f1'])
best      = results[best_name]
print(f"\nBest model: {best_name} (F1={best['f1']:.4f}, Acc={best['acc']:.4f})")

print("\nDetailed report for best model:")
if best['scaled']:
    pred_final = best['model'].predict(X_test_s)
else:
    pred_final = best['model'].predict(X_test)
print(classification_report(y_test, pred_final, target_names=['Human','AI']))

# Save new model
save_scaler = scaler if best['scaled'] else scaler
with open("data/best_model.pkl", "wb") as f:
    pickle.dump({
        'model': best['model'],
        'scaler': scaler,
        'model_name': best_name,
        'feature_cols': FEATURE_COLS,
        'uses_scaling': best['scaled']
    }, f)

with open("data/train_test_split.pkl", "wb") as f:
    pickle.dump((X_train, X_test, y_train, y_test,
                 X_train_s, X_test_s, scaler, FEATURE_COLS), f)

print("\nNew model saved to data/best_model.pkl")
print("Feature columns saved:", len(FEATURE_COLS))
