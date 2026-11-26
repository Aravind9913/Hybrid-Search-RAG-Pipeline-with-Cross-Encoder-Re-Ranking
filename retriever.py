import os
import json
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
CHUNKS_JSON_PATH = os.path.join(BASE_DIR, "chunks.json")
COLLECTION_NAME = "hybrid_rag_docs"


class HybridRetriever:
    def __init__(self):
        # 1. Load raw chunks from JSON and build the BM25 keyword index
        self.chunks = []
        self.bm25 = None
        self.refresh()

        # 2. Connect to the ChromaDB collection
        client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embed_fn
        )

        # 3. Load the Cross-Encoder model for precise re-ranking
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def refresh(self):
        """Reloads chunks.json and re-indexes BM25 in memory."""
        if os.path.exists(CHUNKS_JSON_PATH):
            with open(CHUNKS_JSON_PATH, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            if self.chunks:
                tokenized_chunks = [chunk.lower().split() for chunk in self.chunks]
                self.bm25 = BM25Okapi(tokenized_chunks)
            else:
                self.bm25 = None
        else:
            self.chunks = []
            self.bm25 = None

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Runs ChromaDB + BM25, merges unique chunks, and re-ranks them."""
        vector_chunks = []
        bm25_chunks = []

        # Step A: Top 10 Semantic matches from ChromaDB
        try:
            vector_results = self.collection.query(query_texts=[query], n_results=10)
            if vector_results.get("documents") and len(vector_results["documents"]) > 0:
                vector_chunks = vector_results["documents"][0]
        except Exception as e:
            print(f"[Warning: ChromaDB search failed: {e}]")

        # Step B: Top 10 Keyword matches from BM25
        if self.bm25 and self.chunks:
            tokenized_query = query.lower().split()
            bm25_chunks = self.bm25.get_top_n(tokenized_query, self.chunks, n=min(10, len(self.chunks)))

        # Step C: Combine and remove duplicates
        unique_chunks = list(dict.fromkeys(vector_chunks + bm25_chunks))

        if not unique_chunks:
            return []

        # Step D: Score every (query, chunk) pair with the Cross-Encoder
        pairs = [(query, chunk) for chunk in unique_chunks]
        scores = self.reranker.predict(pairs)

        # Step E: Sort by highest score and return top_k
        ranked = sorted(
            zip(scores, unique_chunks),
            key=lambda x: x[0],
            reverse=True
        )

        results = []
        for score, chunk in ranked[:top_k]:
            results.append({
                "score": round(float(score), 4),
                "text": chunk
            })
        return results


if __name__ == "__main__":
    print("Initializing Hybrid Retriever...")
    retriever = HybridRetriever()

    test_query = "What is Transformer?"
    print(f"\nQuery: {test_query}\n")

    top_chunks = retriever.search(test_query, top_k=3)
    for i, item in enumerate(top_chunks, start=1):
        print(f"--- Rank {i} (Cross-Encoder Score: {item['score']}) ---")
        print(item["text"][:150] + "...")
