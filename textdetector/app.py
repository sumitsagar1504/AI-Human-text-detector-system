import streamlit as st
import pickle
import numpy as np
import re
import nltk
import textstat
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from collections import Counter
import time
import os

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)

st.set_page_config(
    page_title="TextDetector",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&family=DM+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #0A0A0F;
    color: #E8E6F0;
}

.stApp {
    background: #0A0A0F;
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
[data-testid="stToolbar"] { display: none; }

.block-container {
    max-width: 780px !important;
    padding: 0 24px 60px 24px !important;
    margin: 0 auto;
}

.hero-wrap {
    padding: 56px 0 40px 0;
    text-align: center;
    position: relative;
}

.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.18em;
    color: #6B63FF;
    text-transform: uppercase;
    margin-bottom: 18px;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(42px, 8vw, 64px);
    font-weight: 800;
    line-height: 1.0;
    letter-spacing: -0.03em;
    color: #F2F0FF;
    margin: 0 0 6px 0;
}

.hero-title span {
    background: linear-gradient(135deg, #6B63FF 0%, #A78BFA 50%, #60EFFF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 16px;
    font-weight: 300;
    color: #7A7890;
    margin: 16px 0 0 0;
    line-height: 1.6;
}

.stat-row {
    display: flex;
    justify-content: center;
    gap: 10px;
    margin: 28px 0 0 0;
    flex-wrap: wrap;
}

.stat-pill {
    background: rgba(107, 99, 255, 0.08);
    border: 1px solid rgba(107, 99, 255, 0.2);
    border-radius: 100px;
    padding: 6px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: #A78BFA;
    letter-spacing: 0.04em;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(107,99,255,0.3), transparent);
    margin: 36px 0;
}

.stTextArea label {
    font-family: 'Syne', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: #7A7890 !important;
    margin-bottom: 10px !important;
}

.stTextArea textarea {
    background: #13121C !important;
    border: 1px solid rgba(107, 99, 255, 0.2) !important;
    border-radius: 16px !important;
    color: #E8E6F0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 300 !important;
    line-height: 1.7 !important;
    padding: 20px !important;
    resize: vertical !important;
    transition: border-color 0.2s ease !important;
}

.stTextArea textarea:focus {
    border-color: rgba(107, 99, 255, 0.6) !important;
    box-shadow: 0 0 0 3px rgba(107, 99, 255, 0.1) !important;
}

.stTextArea textarea::placeholder {
    color: #3D3B52 !important;
    font-style: italic !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6B63FF 0%, #8B5CF6 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    color: #FFFFFF !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    padding: 16px 32px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    margin-top: 8px !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(107, 99, 255, 0.4) !important;
}

.stButton > button:active {
    transform: translateY(0px) !important;
}

.result-card {
    border-radius: 20px;
    padding: 32px;
    margin: 28px 0;
    position: relative;
    overflow: hidden;
}

.result-card-human {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(6, 182, 212, 0.05) 100%);
    border: 1px solid rgba(16, 185, 129, 0.25);
}

.result-card-ai {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.08) 0%, rgba(168, 85, 247, 0.05) 100%);
    border: 1px solid rgba(239, 68, 68, 0.25);
}

.result-label {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.result-label-human { color: #10B981; }
.result-label-ai    { color: #F87171; }

.result-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 36px;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.02em;
    margin-bottom: 6px;
}

.result-verdict-human { color: #34D399; }
.result-verdict-ai    { color: #FCA5A5; }

.result-desc {
    font-size: 14px;
    font-weight: 300;
    color: #7A7890;
    margin: 0;
}

.conf-section {
    margin: 24px 0;
}

.conf-label-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.conf-name {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    color: #7A7890;
    text-transform: uppercase;
}

.conf-name-human { color: #10B981; }
.conf-name-ai    { color: #F87171; }

.conf-pct {
    font-family: 'Syne', sans-serif;
    font-size: 13px;
    font-weight: 700;
}

.conf-pct-human { color: #34D399; }
.conf-pct-ai    { color: #FCA5A5; }

.conf-track {
    height: 6px;
    background: rgba(255,255,255,0.06);
    border-radius: 100px;
    overflow: hidden;
    margin-bottom: 12px;
}

.conf-fill-human {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #10B981, #34D399);
}

.conf-fill-ai {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #EF4444, #F87171);
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 24px 0;
}

.stat-box {
    background: #13121C;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 18px 16px;
    text-align: center;
}

.stat-box-val {
    font-family: 'Syne', sans-serif;
    font-size: 26px;
    font-weight: 800;
    color: #F2F0FF;
    line-height: 1;
    margin-bottom: 6px;
}

.stat-box-key {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    color: #4A4860;
    text-transform: uppercase;
}

.feat-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin: 8px 0;
}

.feat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #13121C;
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 10px 14px;
}

.feat-key {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: #4A4860;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.feat-val {
    font-family: 'Syne', sans-serif;
    font-size: 13px;
    font-weight: 600;
    color: #A78BFA;
}

.how-section {
    background: #13121C;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
}

.how-title {
    font-family: 'Syne', sans-serif;
    font-size: 13px;
    font-weight: 700;
    color: #6B63FF;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 16px;
}

.how-item {
    display: flex;
    gap: 14px;
    margin-bottom: 12px;
    align-items: flex-start;
}

.how-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #6B63FF;
    margin-top: 7px;
    flex-shrink: 0;
}

.how-text {
    font-size: 13px;
    font-weight: 300;
    color: #7A7890;
    line-height: 1.6;
}

.how-text strong {
    color: #C4C0E0;
    font-weight: 500;
}

.footer {
    text-align: center;
    margin-top: 52px;
    padding-top: 24px;
    border-top: 1px solid rgba(255,255,255,0.05);
}

.footer-text {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: #2E2C42;
    letter-spacing: 0.08em;
}

.stSpinner > div {
    border-top-color: #6B63FF !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "data", "best_model.pkl")
    with open(model_path, "rb") as f:
        return pickle.load(f)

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
             question_ratio, exclaim_ratio, sent_cv]], {
        "sentences": num_sentences,
        "words": num_words,
        "avg sent len": f"{avg_sent_len:.1f}",
        "vocab richness": f"{unique_ratio:.2f}",
        "word entropy": f"{word_entropy:.2f}",
        "readability": f"{flesch:.0f}",
    }


st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-eyebrow">MIT Manipal · Data Mining Lab · 2026</div>
  <h1 class="hero-title">Text<span>Detector</span></h1>
  <p class="hero-sub">Distinguish human writing from AI-generated content<br>using linguistic & statistical analysis</p>
  <div class="stat-row">
    <span class="stat-pill">94.0% accuracy</span>
    <span class="stat-pill">LightGBM · Ensemble</span>
    <span class="stat-pill">13 features</span>
    <span class="stat-pill">90,605 training samples</span>
  </div>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


text_input = st.text_area(
    "Paste your text below",
    height=220,
    placeholder="Type or paste any paragraph here — an essay, news article, email, or anything else you want to analyse...",
    label_visibility="visible"
)

analyze_btn = st.button("Analyse Text →", use_container_width=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


if analyze_btn:
    if not text_input.strip():
        st.warning("Please enter some text to analyse.")
    elif len(text_input.split()) < 20:
        st.warning("Please enter at least 20 words for accurate results.")
    else:
        with st.spinner("Analysing linguistic patterns…"):
            time.sleep(0.4)
            try:
                saved  = load_model()
                model  = saved['model']
                scaler = saved['scaler']
                uses_scaling = saved.get('uses_scaling', True)

                features, stats = extract_features(text_input)

                try:
                    if uses_scaling:
                        fs = scaler.transform(features)
                    else:
                        fs = features
                    prob = model.predict_proba(fs)[0]
                    pred = model.predict(fs)[0]
                except Exception as e:
                    print("Prediction error:", e)
                    prob = model.predict_proba(features)[0]
                    pred = model.predict(features)[0]

                human_pct = prob[0] * 100
                ai_pct    = prob[1] * 100

                if pred == 0:
                    st.markdown(f"""
                    <div class="result-card result-card-human">
                      <div class="result-label result-label-human">VERDICT</div>
                      <div class="result-verdict result-verdict-human">Human Written</div>
                      <p class="result-desc">This text shows natural, varied linguistic patterns consistent with human authorship.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card result-card-ai">
                      <div class="result-label result-label-ai">VERDICT</div>
                      <div class="result-verdict result-verdict-ai">AI Generated</div>
                      <p class="result-desc">This text exhibits uniform structure and statistical patterns typical of AI language models.</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="conf-section">
                  <div class="conf-label-row">
                    <span class="conf-name">Human probability</span>
                    <span class="conf-pct conf-pct-human">{human_pct:.1f}%</span>
                  </div>
                  <div class="conf-track">
                    <div class="conf-fill-human" style="width:{human_pct:.1f}%"></div>
                  </div>
                  <div class="conf-label-row">
                    <span class="conf-name">AI probability</span>
                    <span class="conf-pct conf-pct-ai">{ai_pct:.1f}%</span>
                  </div>
                  <div class="conf-track">
                    <div class="conf-fill-ai" style="width:{ai_pct:.1f}%"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="stats-grid">
                  <div class="stat-box">
                    <div class="stat-box-val">{stats['words']}</div>
                    <div class="stat-box-key">Words</div>
                  </div>
                  <div class="stat-box">
                    <div class="stat-box-val">{stats['sentences']}</div>
                    <div class="stat-box-key">Sentences</div>
                  </div>
                  <div class="stat-box">
                    <div class="stat-box-val">{stats['avg sent len']}</div>
                    <div class="stat-box-key">Avg words / sent</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="feat-grid">
                  <div class="feat-row">
                    <span class="feat-key">Vocab richness</span>
                    <span class="feat-val">{stats['vocab richness']}</span>
                  </div>
                  <div class="feat-row">
                    <span class="feat-key">Word entropy</span>
                    <span class="feat-val">{stats['word entropy']}</span>
                  </div>
                  <div class="feat-row">
                    <span class="feat-key">Readability</span>
                    <span class="feat-val">{stats['readability']}</span>
                  </div>
                  <div class="feat-row">
                    <span class="feat-key">Model</span>
                    <span class="feat-val">SVM · RBF</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error analyzing text: {e}")

else:
    st.markdown("""
    <div class="how-section">
      <div class="how-title">How it works</div>
      <div class="how-item">
        <div class="how-dot"></div>
        <div class="how-text"><strong>Linguistic features</strong> — Sentence length variance (burstiness), unique word ratio, punctuation density, and stopword patterns are extracted from the text.</div>
      </div>
      <div class="how-item">
        <div class="how-dot"></div>
        <div class="how-text"><strong>Entropy analysis</strong> — Word and character entropy measure randomness. Human text is naturally more unpredictable; AI text follows tighter statistical distributions.</div>
      </div>
      <div class="how-item">
        <div class="how-dot"></div>
        <div class="how-text"><strong>Readability scoring</strong> — Flesch Reading Ease and Gunning Fog Index capture how AI tends to write in more uniformly complex sentences compared to humans.</div>
      </div>
      <div class="how-item">
        <div class="how-dot"></div>
        <div class="how-text"><strong>SVM classification</strong> — All 13 features are fed into a Support Vector Machine with RBF kernel, trained on 90,605 samples, achieving 91.55% accuracy.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("""
<div class="footer">
  <div class="footer-text">TEXTDETECTOR · MIT MANIPAL · DATA MINING LAB · SEMESTER VI · IT-B</div>
</div>
""", unsafe_allow_html=True)
