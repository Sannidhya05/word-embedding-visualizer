import streamlit as st
import gensim.downloader as api
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import random

# -----------------------------
# CONFIG + STYLE
# -----------------------------
st.set_page_config(page_title="Semantic Universe", layout="wide")

st.markdown("""
<style>
.big-title {font-size: 46px; font-weight: bold; text-align: center;}
.subtitle {font-size: 18px; text-align: center; color: #aaa;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🌌 Semantic Universe</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Explore Language as Geometry • Vectors • Meaning</div>', unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return api.load("glove-wiki-gigaword-300")

with st.spinner("Loading embeddings..."):
    model = load_model()

# -----------------------------
# HELPER
# -----------------------------
def reduce_3d(words):
    vecs = np.array([model[w] for w in words])
    return PCA(n_components=3).fit_transform(vecs)

def glow_scatter(x, y, z, text, size=5):
    return go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers+text',
        text=text,
        marker=dict(size=size, opacity=0.9)
    )

# -----------------------------
# SIDEBAR
# -----------------------------
mode = st.sidebar.radio("Mode", [
    "🌌 Semantic Galaxy",
    "🔍 Similarity",
    "🧩 Analogy",
    "🧠 Relationship Playground",
    "⚖️ Bias Control",
    "🔮 Word Suggestion"
])

# -----------------------------
# 🌌 GALAXY
# -----------------------------
if mode == "🌌 Semantic Galaxy":
    st.subheader("🌌 Semantic Galaxy")

    n = st.slider("Words", 100, 500, 250)

    if st.button("Generate Galaxy"):
        vocab = [w for w in model.index_to_key if w.isalpha()]
        words = random.sample(vocab, n)

        reduced = reduce_3d(words)
        kmeans = KMeans(n_clusters=7, random_state=42).fit(reduced)

        fig = go.Figure()

        for i in range(7):
            idx = [j for j in range(len(words)) if kmeans.labels_[j] == i]
            fig.add_trace(go.Scatter3d(
                x=[reduced[j][0] for j in idx],
                y=[reduced[j][1] for j in idx],
                z=[reduced[j][2] for j in idx],
                mode='markers',
                text=[words[j] for j in idx],
                marker=dict(size=3),
                name=f"Cluster {i+1}"
            ))

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# 🔍 SIMILARITY
# -----------------------------
elif mode == "🔍 Similarity":
    word = st.text_input("Enter word")

    if st.button("Find"):
        if word in model:
            sims = model.most_similar(word)
            words = [word] + [w for w,_ in sims[:5]]

            reduced = reduce_3d(words)

            fig = go.Figure()
            fig.add_trace(glow_scatter(reduced[:,0], reduced[:,1], reduced[:,2], words))
            fig.update_layout(template="plotly_dark")

            st.write(sims[:5])
            st.plotly_chart(fig)

# -----------------------------
# 🧩 ANALOGY + MORPH
# -----------------------------
elif mode == "🧩 Analogy":
    w1 = st.text_input("Word 1")
    w2 = st.text_input("Word 2")
    w3 = st.text_input("Word 3")

    if st.button("Solve"):
        if w1 in model and w2 in model and w3 in model:
            res = model.most_similar(positive=[w1, w3], negative=[w2])[0][0]
            st.success(f"{w1} - {w2} + {w3} ≈ {res}")

            path = [w1, w3, res]
            reduced = reduce_3d(path)

            fig = go.Figure()

            fig.add_trace(go.Scatter3d(
                x=reduced[:,0],
                y=reduced[:,1],
                z=reduced[:,2],
                mode='lines+markers+text',
                text=path
            ))

            fig.update_layout(title="Morph Path", template="plotly_dark")
            st.plotly_chart(fig)

# -----------------------------
# 🧠 RELATIONSHIP
# -----------------------------
elif mode == "🧠 Relationship Playground":
    A = st.text_input("From")
    B = st.text_input("To")
    base = st.text_input("Apply to")

    if st.button("Apply Direction"):
        if A in model and B in model and base in model:

            res = model.most_similar(
                positive=[base, B],
                negative=[A],
                topn=5
            )

            words = [A, B, base] + [w for w,_ in res]
            reduced = reduce_3d(words)

            fig = go.Figure()
            fig.add_trace(glow_scatter(reduced[:,0], reduced[:,1], reduced[:,2], words))

            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig)

            st.write(res)

# -----------------------------
# ⚖️ BIAS
# -----------------------------
elif mode == "⚖️ Bias Control":
    word = st.text_input("Word")
    bias = st.slider("Gender Bias", -2.0, 2.0, 0.0)

    if st.button("Apply"):
        if word in model:
            direction = model["woman"] - model["man"]
            new_vec = model[word] + bias * direction

            res = model.similar_by_vector(new_vec, topn=5)

            words = [word] + [w for w,_ in res]
            reduced = reduce_3d(words)

            fig = go.Figure()
            fig.add_trace(glow_scatter(reduced[:,0], reduced[:,1], reduced[:,2], words))
            fig.update_layout(template="plotly_dark")

            st.write(res)
            st.plotly_chart(fig)

# -----------------------------
# 🔮 WORD SUGGESTION
# -----------------------------
elif mode == "🔮 Word Suggestion":
    word = st.text_input("Enter word")

    if st.button("Suggest"):
        if word in model:
            preds = model.most_similar(word, topn=5)

            words = [word] + [w for w,_ in preds]
            reduced = reduce_3d(words)

            fig = go.Figure()
            fig.add_trace(glow_scatter(reduced[:,0], reduced[:,1], reduced[:,2], words))

            for i in range(1, len(words)):
                fig.add_trace(go.Scatter3d(
                    x=[reduced[0][0], reduced[i][0]],
                    y=[reduced[0][1], reduced[i][1]],
                    z=[reduced[0][2], reduced[i][2]],
                    mode='lines',
                    showlegend=False
                ))

            fig.update_layout(template="plotly_dark")

            st.write(preds)
            st.plotly_chart(fig)