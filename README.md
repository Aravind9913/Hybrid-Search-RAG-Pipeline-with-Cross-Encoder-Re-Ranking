# ⚡ Hybrid Search RAG Pipeline with Cross-Encoder Re-Ranking

An end-to-end, high-performance Retrieval-Augmented Generation (RAG) system combining **BM25 keyword search**, **ChromaDB dense vector embeddings**, and a **Hugging Face Cross-Encoder re-ranker**, served with an interactive web dashboard and powered by **Groq Cloud LLaMA-3.3-70B**.

---

## 🌟 Why Hybrid Search + Re-Ranking?

Standard (naive) vector RAG often fails when users search for exact product names, error codes, abbreviations, or numbers. 

This system solves that enterprise challenge through a **4-stage retrieval pipeline**:
1. **Query Rewriting:** Converts conversational follow-up questions into clear standalone search queries using short-term conversation memory.
2. **Dual-Channel Retrieval:**
   - **ChromaDB (Dense Semantic Search):** Captures conceptual meaning using `sentence-transformers/all-MiniLM-L6-v2` embeddings (Top 10).
   - **BM25 (Sparse Keyword Search):** Catches exact keyword, token, and phrase matches using `rank-bm25` (Top 10).
3. **Cross-Encoder Re-Ranking:** Merges unique candidates and evaluates all (query, text) pairs simultaneously using `cross-encoder/ms-marco-MiniLM-L-6-v2` to select the true Top 3 most relevant chunks.
4. **Grounded Generation:** Passes the highest-scoring context to **Groq LLaMA-3.3-70B** to generate a factual, hallucination-free answer with source citations.

---

## 🏗️ System Architecture

```
[ User Question ]
       │
       ▼
[ Query Rewriter ] ──► (Turns follow-up into standalone query)
       │
       ├───────────────────────────────┐
       ▼                               ▼
[ ChromaDB Vectors ]           [ BM25 Keywords ]
(Top 10 Semantic Matches)     (Top 10 Exact Matches)
       │                               │
       └───────────────┬───────────────┘
                       ▼
          [ Deduplicate & Merge ]
                       ▼
       [ Cross-Encoder Re-Ranker ]
       (ms-marco-MiniLM-L-6-v2)
                       ▼
          [ Top 3 High-Relevance Chunks ]
                       ▼
       [ Groq Cloud LLaMA-3.3-70B ]
                       ▼
       [ Final Answer + Source Badges ]
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Virtual Environment

Ensure you have Python 3.10+ installed.

```bash
# Clone the repository
git clone https://github.com/your-username/hybrid-rag-reranker.git
cd hybrid-rag-reranker

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install chromadb rank-bm25 sentence-transformers groq pypdf python-dotenv
```

### 3. Configure API Key

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

### 4. Step 1: Ingest Your Documents

Place your technical PDF files into the `data/` folder and run:

```bash
python ingest.py
```
*This extracts text from all PDFs, splits them into chunks with overlap, generates embeddings in `chroma_db/`, and saves tokenized chunks into `chunks.json` for BM25.*

### 5. Step 2: Launch the Web Dashboard

Start the application:

```bash
python app.py
```

* The app will automatically launch your default web browser at `http://127.0.0.1:8000`.
* If you prefer terminal chat mode, run: `python app.py --cli`.

---

## 📂 Project Structure

```plaintext
hybrid-rag-reranker/
├── data/                    # Put your PDF documents here
│   ├── research.pdf         # "Attention Is All You Need"
│   └── research2.pdf        # RAG Survey Paper
├── chroma_db/               # Persistent ChromaDB vector database
├── chunks.json              # Extracted text chunks for BM25 keyword index
├── ingest.py                # Ingestion, chunking, and dual-indexing script
├── retriever.py             # HybridRetriever class (Chroma + BM25 + Cross-Encoder)
├── app.py                   # Groq LLM generation, memory & built-in web server
├── index.html               # Modern, dark-mode web dashboard UI
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## 🛠️ Tech Stack

* **LLM Inference:** [Groq Cloud](https://groq.com/) (`llama-3.3-70b-versatile`)
* **Vector Database:** [ChromaDB](https://www.trychroma.com/)
* **Keyword Search:** [Rank-BM25](https://github.com/dorianbrown/rank_bm25)
* **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
* **Cross-Encoder Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
* **PDF Processing:** `pypdf`
* **Frontend:** HTML5, CSS3, Vanilla JavaScript (Zero build step required)

---

## 📄 License

This project is licensed under the MIT License.
