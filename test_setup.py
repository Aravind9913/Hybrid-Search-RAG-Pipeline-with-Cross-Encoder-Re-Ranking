import os
from dotenv import load_dotenv
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import Groq

# 1. Load environment variables
load_dotenv()

def verify_environment():
    print("1. Checking Groq API Key...")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found! Check your .env file.")
    print("   -> API Key loaded successfully.")

    print("2. Testing ChromaDB initialization...")
    client = chromadb.Client()
    print("   -> ChromaDB ready.")

    print("3. Testing BM25...")
    bm25 = BM25Okapi([["hello", "world"], ["hybrid", "rag"]])
    print("   -> BM25 ready.")

    print("4. Loading Embedding & Cross-Encoder models (this downloads weights on first run)...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("   -> Models loaded successfully!")

if __name__ == "__main__":
    verify_environment()