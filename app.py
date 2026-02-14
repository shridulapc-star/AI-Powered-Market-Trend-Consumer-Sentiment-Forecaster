import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from groq import Groq

st.set_page_config(page_title="AI Market Sentiment Analyzer", layout="wide")

st.title("📊 AI-Powered Market Trend & Sentiment Analyzer")
st.write("Ask questions about Redmi product reviews and insights!")

# ---------------- LOAD DATA ----------------
DATA_PATH = "data/processed/feature_sentiment_cleaned.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["text"] = df["evidence"].astype(str) + " " + df["feature"].astype(str)
    return df

df = load_data()

# ---------------- CREATE EMBEDDINGS ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

model = load_model()

@st.cache_resource
def create_index(texts):
    embeddings = model.encode(texts, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings

index, embeddings = create_index(df["text"].tolist())

# ---------------- GROQ CLIENT ----------------
groq_api_key = os.getenv("GROQ_API_KEY")

client = None
if groq_api_key:
    client = Groq(api_key=groq_api_key)

# ---------------- SEARCH FUNCTION ----------------
def search(query, k=5):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), k)
    return df.iloc[I[0]]

# ---------------- UI ----------------
query = st.text_input("🔍 Ask something like: Why are users unhappy with battery?")

if query:
    results = search(query)

    st.subheader("📌 Retrieved Reviews")
    for _, row in results.iterrows():
        st.write(f"**Sentiment:** {row['sentiment']}")
        st.write(row["evidence"])
        st.divider()

    if client:
        context = " ".join(results["evidence"].tolist())

        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "Analyze customer sentiment."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
            ]
        )

        st.subheader("🤖 AI Insight")
        st.write(response.choices[0].message.content)
