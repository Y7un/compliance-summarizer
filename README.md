
# 🏦 Compliance Summarizer (GenAI Project)

This project demonstrates how to build a **GenAI-powered compliance summarizer**.  
It ingests long regulatory and compliance documents, splits them into smaller chunks,  
creates embeddings, and stores them in a **FAISS vector index** for semantic search.  

---

## 📂 Project Structure

```

compliance-summarizer/
├── data/                  # raw compliance documents (ignored in Git)
├── src/
│   ├── processed/         # chunked documents
│   ├── ingest\_docs.py     # Task 1: ingestion + chunking
│   └── embed\_and\_index.py # Task 2: embeddings + FAISS index + query
├── index/                 # FAISS index + metadata
├── requirements.txt
├── README.md
└── .gitignore

````

---

## 🚀 Usage

### 1. Setup Environment
```bash
git clone https://github.com/<your-username>/compliance-summarizer.git
cd compliance-summarizer

# Create virtual environment
python -m venv venv
# Activate
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
````

### 2. Ingest Documents

Place compliance/regulatory documents inside the `data/` folder, then run:

```bash
python src/ingest_docs.py
```

This generates cleaned and labeled chunks in `src/processed/`.

### 3. Build Embeddings + FAISS Index

```bash
python src/embed_and_index.py build
```

This creates:

* `index/faiss_index.index` → FAISS vector index
* `index/faiss_metadata.json` → metadata mapping chunks to sources

### 4. Query the Index

```bash
python src/embed_and_index.py query --q "customer due diligence requirements" --k 3
```

Returns the top 3 most relevant chunks with document context.

---

## 🛠️ Tech Stack

* **Python 3.10+**
* **[Sentence-Transformers](https://www.sbert.net/)** → embeddings (`all-MiniLM-L6-v2`)
* **[FAISS](https://github.com/facebookresearch/faiss)** → vector search
* **NumPy**, **tqdm** → utilities

---

## 📌 Roadmap

* [x] **Task 1**: Document ingestion + chunking
* [x] **Task 2**: Embedding + FAISS index
* [ ] **Task 3**: Retrieval-Augmented Summarization (RAG)
* [ ] **Task 4**: Streamlit/Gradio interactive demo
* [ ] **Task 5**: Deployment (AWS SageMaker / EC2)

---

## 📄 License

MIT License – feel free to reuse and adapt.


