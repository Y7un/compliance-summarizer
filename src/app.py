import streamlit as st
import numpy as np
import faiss
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer
import os
import json

# ======================
# Load FAISS + metadata
# ======================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_FILE = os.path.join(BASE_DIR, "index", "faiss_index.index")
META_FILE = os.path.join(BASE_DIR, "index", "faiss_metadata.json")


@st.cache_resource
def load_index_and_metadata():
    st.write("Loading FAISS index and metadata...")
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)  # this is already a list
    return index, metadata


@st.cache_resource
def load_models():
    st.write("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    st.write("Loading Flan-T5 summarizer...")
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
    model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    return embedder, tokenizer, model, device


index, metadata = load_index_and_metadata()
embedder, tokenizer, model, device = load_models()

# ======================
# Functions
# ======================
def generate_summary(text):
    inputs = tokenizer("summarize: " + text, return_tensors="pt", max_length=512, truncation=True).to(device)
    outputs = model.generate(
        inputs["input_ids"],
        max_length=200,
        min_length=50,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def query_index(query, top_k=3):
    q_emb = embedder.encode([query])  # FIX: use embedder, not model
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)  # normalize
    D, I = index.search(q_emb, top_k)
    return [(metadata[i], float(D[0][rank])) for rank, i in enumerate(I[0])]


def summarize(query, top_k=3):
    results = query_index(query, top_k=top_k)
    combined_text = " ".join([r[0]["text"] if isinstance(r[0], dict) else str(r[0]) for r in results])
    summary = generate_summary(combined_text)
    return results, summary



# ======================
# Streamlit UI
# ======================
st.title("📝 Compliance Summarizer (Flan-T5 + FAISS)")

query = st.text_input("Enter your query:", "")

if query:
    st.info(f"Searching knowledge base for: **{query}**")
    results, summary = summarize(query, top_k=3)

    st.subheader("📌 Retrieved Chunks")
    for i, (chunk, score) in enumerate(results):
        st.markdown(f"**Chunk {i + 1} (Score {score:.4f})**")
        if isinstance(chunk, dict):
            st.write(chunk.get("text", ""))
            st.caption(f"Source: {chunk.get('source', 'N/A')}")
        else:
            st.write(chunk)
        st.divider()

    st.subheader("✅ Final Summary")
    st.success(summary)
