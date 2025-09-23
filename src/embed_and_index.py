import os
import re
import json
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# FAISS import
try:
    import faiss
except Exception as e:
    raise ImportError("faiss import failed. Install with: pip install faiss-cpu") from e


# === Paths ===
BASE_DIR = Path(__file__).resolve().parents[1]   # project root
PROCESSED_DIR = BASE_DIR / "src" / "processed"   # where [CHUNK] files are stored
INDEX_DIR = BASE_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = INDEX_DIR / "faiss_index.index"
METADATA_PATH = INDEX_DIR / "faiss_metadata.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # free, small & fast


# === Utilities ===
def parse_chunks_from_file(filepath: Path):
    """Extract [CHUNK n] blocks from a processed file, or fallback to full text."""
    text = filepath.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(r"\[CHUNK\s+(\d+)\]\s*(.*?)(?=\n\[CHUNK\s+\d+\]|\Z)", re.DOTALL)
    matches = pattern.findall(text)

    chunks = []
    if matches:
        for idx, chunk_text in matches:
            cleaned = chunk_text.strip()
            if cleaned:
                chunks.append((int(idx), cleaned))
    else:
        # fallback: whole file as one chunk
        cleaned = text.strip()
        if cleaned:
            chunks.append((1, cleaned))
    return chunks


def load_all_chunks(processed_dir: Path):
    """Load all [CHUNK]s from processed directory into metadata rows."""
    rows = []
    files = sorted(processed_dir.glob("*"))

    if not files:
        print(f"[ERROR] No files found in {processed_dir}. Did you run ingestion?")
        return rows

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
    """Generate embeddings for list of texts."""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings.astype("float32")


def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS index (cosine similarity via normalized inner product)."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    embeddings = embeddings / norms

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index_and_metadata(index, metadata_list):
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved FAISS index -> {FAISS_INDEX_PATH}")
    print(f"[INFO] Saved metadata JSON -> {METADATA_PATH}")


def load_index_and_metadata():
    if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Index or metadata not found. Run `build` first.")

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def query_index(query: str, top_k: int = 5):
    index, metadata = load_index_and_metadata()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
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


# === Commands ===
def build_command(args):
    print(f"[INFO] Loading chunks from {PROCESSED_DIR} ...")
    rows = load_all_chunks(PROCESSED_DIR)
    if not rows:
        print("[ERROR] No chunks found. Aborting.")
        return

    texts = [r["text"] for r in rows]
    print(f"[INFO] Found {len(texts)} chunks. Embedding with model {EMBEDDING_MODEL_NAME} ...")

    embeddings = embed_texts(texts)
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    print("[INFO] Building FAISS index ...")
    index = build_faiss_index(embeddings)
    save_index_and_metadata(index, rows)

    print(f"[INFO] FAISS index built with {index.ntotal} vectors.")


def query_command(args):
    q = args.q
    k = args.k
    print(f"[INFO] Query: {q} (top {k})")

    results = query_index(q, top_k=k)
    if not results:
        print("[WARN] No results found.")
        return

    for i, res in enumerate(results, start=1):
        print(f"\n--- Result #{i} (score: {res['score']:.4f}) ---")
        print(f"Doc: {res['doc']}  | chunk_id: {res['chunk_id']}  | source: {res['source_path']}")
        print("Snippet:")
        print(res['text'][:800].replace("\n", " "))


# === Main ===
def main():
    parser = argparse.ArgumentParser(description="Build/query FAISS index for processed chunks")
    sub = parser.add_subparsers(dest="cmd")

    # build
    p_build = sub.add_parser("build", help="Build FAISS index from processed/ chunks")
    p_build.set_defaults(func=build_command)

    # query
    p_query = sub.add_parser("query", help="Query FAISS index")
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
