import os
import sys
import json
import urllib.parse
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from dotenv import load_dotenv
from pypdf import PdfReader
from groq import Groq
from retriever import HybridRetriever, BASE_DIR, CHROMA_DB_DIR, CHUNKS_JSON_PATH, COLLECTION_NAME

# Load .env from exact base directory
load_dotenv(os.path.join(BASE_DIR, ".env"))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Splits raw text into overlapping pieces."""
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


class HybridRAGApp:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("[Warning: GROQ_API_KEY is missing from .env file!]")
            self.groq_client = None
        else:
            self.groq_client = Groq(api_key=api_key.strip())

        self.retriever = HybridRetriever()
        
        # Exact model specified by user
        self.model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

        # Conversational memory
        self.chat_history = []
        self.max_history = 6

    def get_indexed_documents(self) -> list[str]:
        """Lists all PDF filenames in data/ folder."""
        if not os.path.exists(DATA_DIR):
            return []
        return [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]

    def ingest_single_pdf(self, pdf_path: str) -> dict:
        """Extracts, chunks, and indexes a newly uploaded PDF into ChromaDB and BM25."""
        filename = os.path.basename(pdf_path)
        reader = PdfReader(pdf_path)
        text_list = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_list.append(t)

        full_text = "\n".join(text_list)
        if not full_text.strip():
            raise ValueError(f"No extractable text found in '{filename}'. If it is a scanned image, OCR is required.")

        # Chunk the extracted text
        new_chunks = chunk_text(full_text, chunk_size=500, overlap=100)
        if not new_chunks:
            raise ValueError(f"Could not generate text chunks from '{filename}'.")

        # 1. Update chunks.json for BM25
        if os.path.exists(CHUNKS_JSON_PATH):
            try:
                with open(CHUNKS_JSON_PATH, "r", encoding="utf-8") as f:
                    all_chunks = json.load(f)
            except Exception:
                all_chunks = []
        else:
            all_chunks = []

        start_idx = len(all_chunks)
        all_chunks.extend(new_chunks)

        with open(CHUNKS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)

        # 2. Add new chunks to ChromaDB collection
        ids = [f"chunk_{start_idx + i}_{filename[:15]}" for i in range(len(new_chunks))]
        self.retriever.collection.add(documents=new_chunks, ids=ids)

        # 3. Refresh retriever in-memory BM25 index
        self.retriever.refresh()

        return {
            "success": True,
            "filename": filename,
            "chunks_added": len(new_chunks),
            "total_chunks": len(all_chunks),
            "documents": self.get_indexed_documents()
        }

    def _rewrite_query(self, question: str) -> str:
        """Uses conversation history to make follow-up questions standalone."""
        if not self.chat_history or not self.groq_client:
            return question

        rewrite_prompt = (
            "Given the conversation history and a follow-up question, rewrite the follow-up "
            "question to be a clear, standalone search query. Do NOT answer the question—only return "
            "the rewritten search query string."
        )

        messages = [{"role": "system", "content": rewrite_prompt}]
        messages.extend(self.chat_history[-4:])
        messages.append({"role": "user", "content": f"Follow-up: {question}"})

        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[Query rewrite fallback: {e}]")
            return question

    def ask(self, question: str) -> dict:
        """Retrieves context using ChromaDB + BM25 + Re-Ranking, then answers with Groq."""
        if not self.groq_client:
            raise ValueError("GROQ_API_KEY is missing or invalid in your .env file!")

        # 1. Query rewrite
        search_query = self._rewrite_query(question)

        # 2. Retrieve & re-rank top 3 chunks
        top_chunks = self.retriever.search(search_query, top_k=3)

        if not top_chunks:
            context_text = "No relevant context found in the uploaded documents."
        else:
            context_text = "\n\n".join(
                [f"[Source {i+1} | Score: {c['score']}]:\n{c['text']}" for i, c in enumerate(top_chunks)]
            )

        # 3. System prompt
        system_prompt = (
            "You are a helpful and knowledgeable AI research assistant. Use the provided PDF context excerpts "
            "to answer the question accurately and concisely. "
            "If the answer cannot be found in the provided context, state clearly that the "
            "information is not available in the indexed documents."
        )

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.chat_history)
        messages.append({"role": "user", "content": f"PDF Context:\n{context_text}\n\nQuestion: {question}"})

        # 4. Generate response using user's model
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2,
            )
            answer = response.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"Groq API Error: {e}")

        # 5. Update history
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": answer})
        if len(self.chat_history) > self.max_history:
            self.chat_history = self.chat_history[-self.max_history:]

        return {
            "answer": answer,
            "search_query": search_query,
            "sources": top_chunks,
        }

    def clear_memory(self):
        self.chat_history = []


# ==============================================================================
# WEB SERVER & API ENDPOINTS
# ==============================================================================
rag_instance = None


class RAGHTTPRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        # Serve frontend HTML
        if self.path in ["/", "/index.html"]:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html_file = os.path.join(BASE_DIR, "index.html")
            with open(html_file, "rb") as f:
                self.wfile.write(f.read())
            return

        # Status & document list endpoint
        if self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {
                "status": "ready",
                "model": rag_instance.model_name,
                "documents": rag_instance.get_indexed_documents()
            }
            self.wfile.write(json.dumps(payload).encode("utf-8"))
            return

        super().do_GET()

    def do_POST(self):
        # 1. PDF Upload Endpoint
        if self.path == "/api/upload":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                raw_filename = self.headers.get("X-Filename", "uploaded_doc.pdf")
                filename = urllib.parse.unquote(raw_filename)
                filename = os.path.basename(filename)

                pdf_bytes = self.rfile.read(content_length)
                save_path = os.path.join(DATA_DIR, filename)

                with open(save_path, "wb") as f:
                    f.write(pdf_bytes)

                stats = rag_instance.ingest_single_pdf(save_path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps(stats).encode("utf-8"))
            except Exception as e:
                import traceback
                print("\n[Upload Error]:")
                traceback.print_exc()
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        # 2. Chat Endpoint
        if self.path == "/api/chat":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode("utf-8")
                data = json.loads(body)
                question = data.get("question", "").strip()

                if not question:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Question cannot be empty."}).encode("utf-8"))
                    return

                result = rag_instance.ask(question)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            except Exception as e:
                import traceback
                print("\n[Chat Error]:")
                traceback.print_exc()
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        # 3. Clear Memory Endpoint
        if self.path == "/api/clear":
            rag_instance.clear_memory()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "cleared"}).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()


def start_web_server(port: int = 8000):
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, RAGHTTPRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"\n========================================================")
    print(f"🚀 Hybrid RAG Assistant is running at: {url}")
    print(f"👉 Model: {rag_instance.model_name}")
    print(f"👉 Opening your browser automatically...")
    print(f"🛑 Press Ctrl+C in this terminal anytime to stop.")
    print(f"========================================================\n")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server. Goodbye!")
        httpd.server_close()


if __name__ == "__main__":
    print("Initializing Hybrid RAG Assistant...")
    rag_instance = HybridRAGApp()
    start_web_server(port=8000)
