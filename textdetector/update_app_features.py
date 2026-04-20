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

print("Model:", saved['model_name'])
print("Features:", saved['feature_cols'])
print("Uses scaling:", saved.get('uses_scaling', True))

stop_words = set(stopwords.words('english'))

def extract_features_v2(text):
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
    sent_len_std  = np.std(sent_lengths) if len(sent_lengths) > 1 else 0
    sent_range    = (max(sent_lengths) - min(sent_lengths)) if len(sent_lengths) > 1 else 0
    stopword_ratio = sum(1 for w in words_only if w in stop_words) / num_words
    punct_density  = sum(1 for c in text if c in '.,!?;:') / num_chars
    unique_ratio   = len(set(words_only)) / num_words
    flesch  = textstat.flesch_reading_ease(text)
    gunning = textstat.gunning_fog(text)
    counts = Counter(words_only)
    probs  = [c / num_words for c in counts.values()]
    word_entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    cc     = Counter(text.lower())
    probs2 = [c / num_chars for c in cc.values()]
    char_entropy = -sum(p * np.log2(p) for p in probs2 if p > 0)
    transition_words = ['furthermore','additionally','moreover','consequently',
                        'therefore','subsequently','nevertheless','notwithstanding',
                        'henceforth','utilizing','implementing','demonstrating',
                        'facilitating','optimizing','leveraging','encompassing']
    transition_ratio = sum(1 for w in words_only if w in transition_words) / num_words
    first_person = ['i','me','my','myself','mine']
    fp_ratio       = sum(1 for w in words_only if w in first_person) / num_words
    question_ratio = text.count('?') / num_chars
    exclaim_ratio  = text.count('!') / num_chars
    sent_cv        = sent_len_std / avg_sent_len if avg_sent_len > 0 else 0
    return [[num_sentences, num_words, num_chars,
             avg_word_len, avg_sent_len, sent_len_var,
             stopword_ratio, punct_density, unique_ratio,
             flesch, gunning, word_entropy, char_entropy,
             sent_range, transition_ratio, fp_ratio,
             question_ratio, exclaim_ratio, sent_cv]]

ai_text_1 = """Artificial intelligence has emerged as a transformative technology with significant
implications across multiple domains of human endeavor. The systematic implementation of
machine learning algorithms enables organizations to optimize their operational efficiency
while simultaneously reducing costs. Furthermore, the integration of neural network
architectures facilitates enhanced pattern recognition capabilities, leading to improved
decision-making processes across various sectors of the economy."""

ai_text_2 = "There are many different best seller lists that are published by various organizations, and the New York Times is just one of them. The New York Times best seller list is a weekly list that ranks the best-selling books in the United States based on sales data from a number of different retailers. The list is published in the New York Times newspaper and is widely considered to be one of the most influential best seller lists in the book industry. Additionally, the term 'best seller' is often used more broadly to refer to any book that is selling well, regardless of whether it is on a specific best seller list or not."

human_text = "I remember the first time I tried to cook for myself. I burned the pasta somehow. The smoke alarm went off and my neighbor knocked. We ended up ordering pizza together. Life works in weird ways like that honestly."

model  = saved['model']
scaler = saved['scaler']
uses_scaling = saved.get('uses_scaling', True)

test_cases = [
    ("HUMAN (expect: Human)", human_text),
    ("AI 1 (expect: AI)", ai_text_1),
    ("AI 2 (expect: AI)", ai_text_2)
]

for label, text in test_cases:
    feats = extract_features_v2(text)
    fs = scaler.transform(feats) if uses_scaling else feats
    prob = model.predict_proba(fs)[0]
    pred = model.predict(fs)[0]
    print(f"\n{label}")
    print(f"  -> Prediction: {'Human' if pred==0 else 'AI'} | Human: {prob[0]*100:.1f}% | AI: {prob[1]*100:.1f}%")

print("\nVerification complete!")
