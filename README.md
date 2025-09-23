# 📝 Compliance Summarizer (FAISS + Flan-T5 + Streamlit)

## 📌 Overview
The **Compliance Summarizer** is a semantic search and summarization tool that helps users query compliance-related documents. It combines **FAISS** for similarity search, **SentenceTransformers** for embeddings, and **Flan-T5** for abstractive summarization, all wrapped in a **Streamlit** web interface.  

---

## ⚙️ Features
- 🔍 **Semantic Search**: Retrieve the most relevant text chunks using FAISS.  
- 🤖 **Summarization**: Generate concise summaries with Google’s **Flan-T5**.  
- ⚡ **Fast Retrieval**: Uses prebuilt embeddings and FAISS for efficient search.  
- 🌐 **Streamlit UI**: Clean, interactive interface to query and view results.  
- 📊 **Scoring**: Shows similarity scores for each retrieved chunk.  

---

## 🏗️ Architecture
1. **User Input**: Enter a query in Streamlit.  
2. **Embedding**: Query embedded via `SentenceTransformer(all-MiniLM-L6-v2)`.  
3. **Similarity Search**: FAISS retrieves top-k most relevant text chunks.  
4. **Concatenation**: Retrieved chunks combined into one context.  
5. **Summarization**: Flan-T5 generates a concise human-readable summary.  
6. **Output**: Streamlit displays retrieved chunks with scores + summary.  

---

## 📂 Project Structure
```

compliance-summarizer/
│
├── index/
│   ├── faiss\_index.index          # FAISS vector index
│   ├── faiss\_metadata.json        # Metadata mapping index IDs → text chunks
│
├── src/
│   ├── summarizer.py              # Core summarization script (CLI)
│   ├── app.py                     # Streamlit web app
│
├── venv/                          # Virtual environment (ignored in git)
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation

````

---

## 🚀 Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/compliance-summarizer.git
cd compliance-summarizer
````

### 2️⃣ Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### **Command Line**

Run summarizer directly:

```bash
python src/summarizer.py
```

### **Streamlit App**

Launch the web interface:

```bash
streamlit run src/app.py
```

Then open the app in your browser:

* Local: [http://localhost:8501](http://localhost:8501)
* Network: `http://<your-ip>:8501`

---

## 🖼️ Example

**Query**:

```
What are the compliance requirements for data retention?
```

**Retrieved Chunks**:

* "Data must be retained for 7 years under financial regulation X..."
* "Retention policies differ by jurisdiction but minimum periods apply..."

**Generated Summary**:

```
Organizations must retain data for at least 7 years to comply with financial regulations, with retention policies varying across jurisdictions.
```

---

## 📚 Tech Stack

* [FAISS](https://github.com/facebookresearch/faiss) → Vector similarity search
* [SentenceTransformers](https://www.sbert.net/) → Embedding model (`all-MiniLM-L6-v2`)
* [Hugging Face Transformers](https://huggingface.co/) → Flan-T5 summarizer
* [PyTorch](https://pytorch.org/) → Model execution
* [Streamlit](https://streamlit.io/) → Web UI

---

## 🛠️ Future Improvements

* 📂 Upload & re-index documents directly from the UI.
* 🔧 Support larger models (`flan-t5-base` / `flan-t5-large`).
* ✨ Highlight retrieved text within original documents.
* 🐳 Dockerize for deployment.

