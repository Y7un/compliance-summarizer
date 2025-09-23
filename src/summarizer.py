import os
import json
import faiss
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import T5Tokenizer, T5ForConditionalGeneration
import numpy as np


# =========================
# Path setup (absolute)
# =========================
BASE_DIR = Path(__file__).resolve().parents[1]  # project root
INDEX_FILE = BASE_DIR / "index" / "faiss_index.index"
METADATA_FILE = BASE_DIR / "index" / "faiss_metadata.json"

# =========================
# Load FAISS index + metadata
# =========================
print("Loading FAISS index and metadata...")
if not INDEX_FILE.exists():
    raise FileNotFoundError(f"FAISS index file not found at {INDEX_FILE}")
if not METADATA_FILE.exists():
    raise FileNotFoundError(f"Metadata file not found at {METADATA_FILE}")

index = faiss.read_index(str(INDEX_FILE))  # faiss requires str, not Path
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# =========================
# Load embedding model
# =========================
print("Loading embedding model...")
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# =========================
# Load summarizer model (Flan-T5)
# =========================
print("Loading Flan-T5 summarizer...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device set to {device}")

tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
summarizer_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small").to(device)

# =========================
# Query function
# =========================
def query_index(query: str, top_k: int = 3):
    """Search FAISS index and return top_k results with metadata."""
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        m = metadata[idx]
        results.append({
            "score": float(score),
            "doc": m.get("doc"),
            "chunk_id": m.get("chunk_id"),
            "text": m.get("text"),
            "source_path": m.get("source_path")
        })
    return results


# =========================
# Summarize function
# =========================
def summarize(query: str, top_k: int = 3):
    print(f"[DEBUG] Query received: {query}")
    results = query_index(query, top_k=top_k)

    if not results:
        print("[DEBUG] Retrieved 0 chunks")
        return "No relevant chunks found."

    print(f"[DEBUG] Retrieved {len(results)} chunks")

    combined_text = " ".join([r["text"] for r in results])
    input_text = f"summarize: {query} context: {combined_text}"

    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
    summary_ids = summarizer_model.generate(
        inputs["input_ids"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# =========================
# Main execution
# =========================
if __name__ == "__main__":
    query = input("Enter your query: ")
    result = summarize(query, top_k=3)
    print("\nFinal Summary:\n", result)
