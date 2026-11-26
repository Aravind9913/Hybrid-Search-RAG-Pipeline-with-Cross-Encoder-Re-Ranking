import os
import json
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

# Configuration paths
DATA_DIR = "data"
CHROMA_DB_DIR = "./chroma_db"
CHUNKS_JSON_PATH = "chunks.json"
COLLECTION_NAME = "hybrid_rag_docs"


def extract_text_from_folder(folder_path: str) -> str:
    """Finds all PDFs in the data/ folder and extracts their text."""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' not found.")
    
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found inside '{folder_path}/'.")

    all_text = []
    for filename in pdf_files:
        file_path = os.path.join(folder_path, filename)
        print(f"   -> Reading {filename}...")
        reader = PdfReader(file_path)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                all_text.append(text)
                
    return "\n".join(all_text)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Splits text into overlapping pieces so sentences aren't cut in half."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - overlap)

    return chunks


def build_indexes(chunks: list[str]):
    """Saves chunks to chunks.json (for BM25) and ChromaDB (for vectors)."""
    # 1. Save plain text chunks for BM25 keyword search
    with open(CHUNKS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"   -> Saved {len(chunks)} chunks to {CHUNKS_JSON_PATH}")

    # 2. Initialize local ChromaDB database
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # Clear old data if you run this script again
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn
    )

    # 3. Store chunks as vectors in ChromaDB
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids)
    print(f"   -> Indexed {len(chunks)} chunks into ChromaDB")


if __name__ == "__main__":
    print("Step 1: Extracting text from all PDFs in data/...")
    raw_text = extract_text_from_folder(DATA_DIR)

    print("Step 2: Splitting text into chunks...")
    text_chunks = chunk_text(raw_text, chunk_size=500, overlap=100)
    print(f"   -> Total chunks created: {len(text_chunks)}")

    print("Step 3: Saving to BM25 JSON and ChromaDB...")
    build_indexes(text_chunks)
    print("Day 2 Ingestion Complete!")