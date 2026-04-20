# 📰 AI Fake News Reasoning Engine

## 🚀 Overview
The **AI Fake News Reasoning Engine** is a hybrid intelligent system that detects whether a news statement is **Real or Fake** and provides **explainable reasoning**.

This project combines **Machine Learning, Semantic Search, and Rule-Based Reasoning** to ensure both **accuracy and interpretability**.

---

## ✨ Features

- 🔍 Fake / Real News Classification  
- 📊 Confidence Score  
- 🧠 Explainable Reasoning  
- 🔎 Evidence Retrieval using semantic similarity  
- ⚡ Fast and lightweight Streamlit app  
- 🎨 Clean and modern UI  

---

## 🧠 Approach

This project uses a **Hybrid AI System**:

### 1. Machine Learning
- TF-IDF Vectorization
- Linear SVM (LinearSVC)

### 2. Semantic Search
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Retrieves closest matching evidence

### 3. Rule-Based Reasoning
- Handles factual errors (e.g., *"India is a city"*)
- Ensures accurate explanations

---

## 🛠 Tech Stack

- Python  
- Streamlit  
- Scikit-learn  
- Sentence Transformers  
- PyTorch  

---

