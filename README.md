# 🌌 Semantic Universe: Visualizing Meaning in Word Embeddings

## 📌 Overview
This project explores how semantic meaning is encoded in word embeddings using geometric visualization.

We use pre-trained GloVe embeddings to demonstrate:
- Semantic similarity
- Word analogies
- Clustering
- Bias in embeddings
- Vector transformations

---

## 🚀 Features

### 🌌 Semantic Galaxy
Visualize hundreds of words in 3D space forming clusters.

### 🔍 Similarity Search
Find semantically similar words.

### 🧩 Word Analogies
Perform vector arithmetic:
king - man + woman ≈ queen

### 🧠 Relationship Playground
Apply semantic transformations:
man → woman applied to king → queen

### ⚖️ Bias Control
Manipulate embeddings using:
word + bias * (woman - man)

### 🔮 Word Suggestion
Approximate next-word prediction using similarity.

---

## 🧠 Key Concept

Word embeddings represent words as vectors in high-dimensional space.

Semantic relationships are encoded as **directions in vector space**.

---

## ⚙️ Tech Stack

- Python
- Gensim (GloVe embeddings)
- Scikit-learn (PCA, KMeans)
- Plotly (3D visualization)
- Streamlit (UI)

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
streamlit run main.py