import pickle
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import textstat
import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

with open("data/best_model.pkl", "rb") as f:
    saved = pickle.load(f)
with open("data/train_test_split.pkl", "rb") as f:
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled,
     scaler, feature_cols) = pickle.load(f)

model  = saved['model']
scaler = saved['scaler']
print("Model type:", saved['model_name'])
print("Feature columns:", feature_cols)
print("Scaler mean (first 3):", scaler.mean_[:3])

stop_words = set(stopwords.words('english'))

def extract_features(text):
    text = str(text)
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    words_only = [w for w in words if w.isalpha()]
    num_sentences = max(len(sentences), 1)
    num_words     = max(len(words_only), 1)
    num_chars     = max(len(text), 1)
    avg_word_len  = np.mean([len(w) for w in words_only]) if words_only else 0
    avg_sent_len  = num_words / num_sentences
    sent_lengths  = [len(word_tokenize(s)) for s in sentences]
    sent_len_var  = np.var(sent_lengths) if len(sent_lengths) > 1 else 0
    stopword_ratio = sum(1 for w in words_only if w in stop_words) / num_words
    punct_density  = sum(1 for c in text if c in '.,!?;:') / num_chars
    unique_ratio   = len(set(words_only)) / num_words
    flesch         = textstat.flesch_reading_ease(text)
    gunning        = textstat.gunning_fog(text)
    counts = Counter(words_only)
    probs  = [c / num_words for c in counts.values()]
    word_entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    cc    = Counter(text.lower())
    probs2 = [c / num_chars for c in cc.values()]
    char_entropy = -sum(p * np.log2(p) for p in probs2 if p > 0)
    return np.array([[num_sentences, num_words, num_chars,
                      avg_word_len, avg_sent_len, sent_len_var,
                      stopword_ratio, punct_density, unique_ratio,
                      flesch, gunning, word_entropy, char_entropy]])

# Test samples
human_text = """I remember the first time I tried to cook for myself after moving out.
I burned the pasta somehow, I don't even know how that's possible, but I did.
The smoke alarm went off and my neighbor knocked on the door to check if everything was okay.
We ended up ordering pizza together and he became one of my closest friends.
It's funny how accidents bring people together sometimes. Life works in weird ways like that."""

ai_text = """Artificial intelligence has emerged as a transformative technology with significant
implications across multiple domains of human endeavor. The systematic implementation of
machine learning algorithms enables organizations to optimize their operational efficiency
while simultaneously reducing costs. Furthermore, the integration of neural network
architectures facilitates enhanced pattern recognition capabilities, leading to improved
decision-making processes across various sectors of the economy."""

for label, text in [("HUMAN (should be 0)", human_text), ("AI (should be 1)", ai_text)]:
    feats = extract_features(text)
    print(f"\n--- {label} ---")
    print("Raw features:", dict(zip(feature_cols, feats[0].round(3))))
    fs = scaler.transform(feats)
    prob = model.predict_proba(fs)[0]
    pred = model.predict(fs)[0]
    print(f"Prediction: {pred} ({'Human' if pred==0 else 'AI'})")
    print(f"Human prob: {prob[0]*100:.1f}%  AI prob: {prob[1]*100:.1f}%")

print("\n--- DIAGNOSIS COMPLETE ---")
