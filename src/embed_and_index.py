import os
import re
import json
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# try import faiss
try:
    import faiss
except Exception as e:
    raise ImportError("faiss import failed. Install faiss-cpu: pip install faiss-cpu") from e


BASE_DIR = Path(__file__).resolve().parents[1]   # project root
PROCESSED_DIR = BASE_DIR / "src" / "processed"
INDEX_DIR = BASE_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = INDEX_DIR / "faiss_index.index"
METADATA_PATH = INDEX_DIR / "faiss_metadata.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # free, small & fast


def parse_chunks_from_file(filepath: Path):
    """Parse [CHUNK N] blocks from a processed file and return list of (chunk_idx, text)."""
    text = filepath.read_text(encoding="utf-8")
    # pattern finds [CHUNK <num>] followed by text up to next [CHUNK ...] or EOF
    pattern = re.compile(r"\[CHUNK\s+(\d+)\]\s*(.*?)(?=\n\[CHUNK\s+\d+\]|\Z)", re.DOTALL)
    matches = pattern.findall(text)
    chunks = []
    if matches:
        for m in matches:
            idx, chunk_text = m
            cleaned = chunk_text.strip()
            if cleaned:
                chunks.append((int(idx), cleaned))
    else:
        # fallback: treat whole file as one chunk
        cleaned = text.strip()
        if cleaned:
            chunks.append((1, cleaned))
    return chunks


def load_all_chunks(processed_dir: Path):
    """Load all chunks from processed directory. Return list of dicts with metadata."""
    files = sorted(processed_dir.glob("*"))
    rows = []
    for f in files:
        if f.is_file() and f.stat().st_size > 0:
            chunks = parse_chunks_from_file(f)
            for idx, chunk_text in chunks:
                rows.append({
                    "doc": f.name,
                    "chunk_id": idx,
                    "text": chunk_text,
                    "source_path": str(f)
                })
    return rows


def embed_texts(texts, model_name=EMBEDDING_MODEL_NAME, batch_size=32):
    """Return numpy array of embeddings for list of texts."""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return embeddings.astype("float32")


def build_faiss_index(embeddings: np.ndarray):
    """
    Build a FAISS index using inner product (we'll normalize embeddings for cosine similarity)
    Returns the FAISS index.
    """
    # Normalize embeddings to unit length -> cosine similarity via inner product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # prevent divide by zero
    norms[norms == 0.0] = 1.0
    embeddings = embeddings / norms

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product = cosine for normalized vectors
    index.add(embeddings)
    return index


def save_index_and_metadata(index, metadata_list, index_path=FAISS_INDEX_PATH, metadata_path=METADATA_PATH):
    faiss.write_index(index, str(index_path))
    # Save metadata list
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)
    print(f"Saved FAISS index -> {index_path}")
    print(f"Saved metadata JSON -> {metadata_path}")


def load_index_and_metadata(index_path=FAISS_INDEX_PATH, metadata_path=METADATA_PATH):
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Index or metadata file not found; run build first.")
    index = faiss.read_index(str(index_path))
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def query_index(query: str, top_k: int = 5, model_name=EMBEDDING_MODEL_NAME):
    index, metadata = load_index_and_metadata()
    model = SentenceTransformer(model_name)
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    # normalize
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = index.search(q_emb, top_k)   # D: scores, I: indices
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


def build_command(args):
    print("Loading chunks from:", PROCESSED_DIR)
    rows = load_all_chunks(PROCESSED_DIR)
    if not rows:
        print("No chunks found in processed/. Make sure you ran ingestion and have files there.")
        return

    texts = [r["text"] for r in rows]
    print(f"Found {len(texts)} chunks. Embedding with model:", EMBEDDING_MODEL_NAME)

    embeddings = embed_texts(texts, model_name=EMBEDDING_MODEL_NAME)
    print("Embeddings shape:", embeddings.shape)

    print("Building FAISS index (cosine via normalized inner product)...")
    index = build_faiss_index(embeddings)
    save_index_and_metadata(index, rows)


def query_command(args):
    q = args.q
    k = args.k
    print(f"Query: {q}\nTop k: {k}")
    results = query_index(q, top_k=k)
    if not results:
        print("No results found.")
        return
    for i, res in enumerate(results, start=1):
        print(f"\n--- Result #{i}  (score: {res['score']:.4f}) ---")
        print(f"Doc: {res['doc']}  | chunk_id: {res['chunk_id']}  | source: {res['source_path']}")
        print("Text snippet:")
        print(res['text'][:800].replace("\n", " "))  # show first 800 chars


def main():
    parser = argparse.ArgumentParser(description="Build/query FAISS index for processed chunks")
    sub = parser.add_subparsers(dest="cmd")

    p_build = sub.add_parser("build", help="Build FAISS index from processed/ chunks")
    p_build.set_defaults(func=build_command)

    p_query = sub.add_parser("query", help="Query the FAISS index")
    p_query.add_argument("--q", type=str, required=True, help="Query string")
    p_query.add_argument("--k", type=int, default=5, help="Top K results")
    p_query.set_defaults(func=query_command)

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
