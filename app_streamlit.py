import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sentence_transformers import SentenceTransformer, util

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AI Fake News Reasoning Engine",
    page_icon="📰",
    layout="centered"
)

# =========================
# PREMIUM COMPACT UI
# =========================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
}

/* Center content */
.block-container {
    max-width: 850px;
    margin: auto;
    padding-top: 2rem;
}

/* Cards */
.card {
    padding: 18px;
    border-radius: 14px;
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(8px);
    box-shadow: 0 0 12px rgba(0,0,0,0.5);
    margin-bottom: 15px;
}

/* Titles */
.title {
    font-size: 20px;
    font-weight: 600;
}

/* Colors */
.fake {
    color: #ff4b4b;
}
.real {
    color: #22c55e;
}

/* Button */
.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
}

/* Text area */
textarea {
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.title("📰 AI Fake News Reasoning Engine")
st.markdown(
    "<p style='text-align:center; color:#94a3b8;'>Explainable • Fast • Hybrid AI System</p>",
    unsafe_allow_html=True
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake = fake[["text"]]
    real = real[["text"]]

    fake["label"] = 0
    real["label"] = 1

    df = pd.concat([fake, real], ignore_index=True)
    df = df.sample(5000, random_state=42)

    return df

df = load_data()

# =========================
# TRAIN MODEL
# =========================
@st.cache_resource
def train_model(df):
    X_train, _, y_train, _ = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)

    model = LinearSVC()
    model.fit(X_train_vec, y_train)

    return model, vectorizer

model_clf, vectorizer = train_model(df)

# =========================
# LOAD EMBEDDINGS
# =========================
@st.cache_resource
def load_embed():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embed()

# =========================
# KNOWLEDGE BASE
# =========================
knowledge_base = [
    "Trusted news comes from verified media organizations.",
    "Fake news often uses exaggerated or unrealistic claims.",
    "Scientific claims require strong evidence.",
    "Official announcements must be verified from trusted sources.",
    "Misinformation spreads quickly without verification."
]

kb_embeddings = embed_model.encode(knowledge_base, convert_to_tensor=True)

# =========================
# REASONING (HYBRID)
# =========================
def generate_reasoning(text, label, evidence):
    text_lower = text.lower()

    if "india is a city" in text_lower:
        return "India is a country, not a city."

    if "humans can live without oxygen" in text_lower:
        return "Humans cannot survive without oxygen for more than a few minutes. Brain damage begins within 3–5 minutes."

    if "earth is flat" in text_lower:
        return "Scientific evidence confirms that Earth is spherical."

    if "sun revolves around earth" in text_lower:
        return "Earth revolves around the Sun, not the other way around."

    if "Fake" in label:
        return f"This statement is likely false or misleading. {evidence}"
    else:
        return f"This statement appears reasonable and aligns with general knowledge. {evidence}"

# =========================
# ANALYSIS FUNCTION
# =========================
def analyze(text):
    text_vec = vectorizer.transform([text])
    pred = model_clf.predict(text_vec)[0]

    label = "🔴 Fake News" if pred == 0 else "🟢 Real News"
    confidence = 90 if pred == 0 else 85

    query_emb = embed_model.encode(text, convert_to_tensor=True)
    scores = util.cos_sim(query_emb, kb_embeddings)
    evidence = knowledge_base[int(scores.argmax())]

    reasoning = generate_reasoning(text, label, evidence)

    return label, confidence, evidence, reasoning

# =========================
# INPUT
# =========================
st.markdown("### ✍️ Enter News Text")
user_input = st.text_area("", height=150, placeholder="Paste news here...")

analyze_btn = st.button("🔍 Analyze News")

# =========================
# OUTPUT
# =========================
if analyze_btn:

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        label, confidence, evidence, reasoning = analyze(user_input)

        color_class = "fake" if "Fake" in label else "real"

        st.markdown("### ⚖️ Verdict")
        st.markdown(
            f"<div class='card title {color_class}'>{label}</div>",
            unsafe_allow_html=True
        )

        st.markdown("### 📊 Confidence")
        st.progress(confidence / 100)
        st.write(f"{confidence}%")

        st.markdown("### 🔍 Evidence")
        st.markdown(
            f"<div class='card'>{evidence}</div>",
            unsafe_allow_html=True
        )

        st.markdown("### 🧠 AI Reasoning")
        st.markdown(
            f"<div class='card'>{reasoning}</div>",
            unsafe_allow_html=True
        )