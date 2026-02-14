import streamlit as st
import pandas as pd

from analytics import generate_alerts, generate_report

# Load dataset (ADD THIS PART)
df = pd.read_csv("data/processed/feature_sentiment_cleaned.csv")

# ---------------- ALERTS ----------------
st.subheader("🚨 Market Alerts")

alerts = generate_alerts(df)

if alerts:
    for alert in alerts:
        st.warning(alert)
else:
    st.success("No major issues detected.")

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

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",   # ✅ Supported model
            messages=[
                {"role": "system", "content": "You are an expert market analyst. Summarize sentiment clearly."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
            ],
            temperature=0.3,
            max_tokens=400
        )

        answer = response.choices[0].message.content

        st.subheader("🤖 AI Insight")
        st.write(answer)

    except Exception as e:
        st.error("Groq API Error — Check API key or model name.")
        st.exception(e)
# ---------------- REPORT GENERATION ----------------
st.subheader("📊 Generate Insight Report")

if st.button("Generate Report"):
    report_path = generate_report(df)
    st.success(f"Report saved at: {report_path}")
# ============================================================
# 🚨 ALERT GENERATION
# ============================================================

def generate_alerts(df):
    alerts = []

    # Check negative sentiment %
    if "sentiment" in df.columns:
        negative_ratio = (df["sentiment"] == "negative").mean()

        if negative_ratio > 0.30:
            alerts.append("⚠️ High negative sentiment detected!")

    # Feature-level complaints
    if "feature" in df.columns and "sentiment" in df.columns:
        feature_issues = (
            df[df["sentiment"] == "negative"]
            .groupby("feature")
            .size()
            .sort_values(ascending=False)
        )

        if len(feature_issues) > 0:
            top_feature = feature_issues.index[0]
            alerts.append(f"🔎 Major complaints related to: {top_feature}")

    return alerts


# ============================================================
# 📊 REPORT GENERATION
# ============================================================

def generate_report(df, save_path="report.txt"):
    summary = []

    summary.append("AI MARKET SENTIMENT REPORT\n")
    summary.append("=" * 40 + "\n")

    if "sentiment" in df.columns:
        sentiment_counts = df["sentiment"].value_counts()

        summary.append("Sentiment Distribution:\n")
        for k, v in sentiment_counts.items():
            summary.append(f"{k}: {v}\n")

    if "feature" in df.columns:
        summary.append("\nTop Mentioned Features:\n")
        feature_counts = df["feature"].value_counts().head(5)

        for k, v in feature_counts.items():
            summary.append(f"{k}: {v}\n")

    with open(save_path, "w", encoding="utf-8") as f:
        f.writelines(summary)

    return save_path
