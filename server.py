from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yaml
import os
import json
import time
import tiktoken
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables
load_dotenv()

app = FastAPI(title="RBI RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------
# Production Logging Setup
# ------------------------------
BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "llm_calls.jsonl"


def log_event(event_data: dict):
    """Appends a structured JSON log to our log file."""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event_data, ensure_ascii=False) + "\n")


def count_tokens(text: str) -> int:
    """Counts tokens using OpenAI's tiktoken."""
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        return len(text) // 4


# ------------------------------
# Load Models & Config
# ------------------------------
with open(BASE_DIR / "configs" / "pipeline.yaml", "r") as f:
    config = yaml.safe_load(f)

emb_config = config.get("embedding", {})
llm_config = config.get("llm", {})

print("🚀 Loading Vector DB and Embedding Model...")
embed_model = SentenceTransformer(emb_config.get("model_name", "BAAI/bge-small-en-v1.5"))
client = chromadb.PersistentClient(path=str(BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")))
collection = client.get_collection(name=emb_config.get("collection_name", "rbi_rag_chunks"))

print("🤖 Connecting to OpenRouter...")
llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)
llm_model = llm_config.get("model_name", "nvidia/nemotron-3-nano-30b-a3b:free")


# ------------------------------
# API Endpoints
# ------------------------------

class ChatRequest(BaseModel):
    query: str = ""


@app.get("/")
def read_index():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/chat")
def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    query = request.query

    if not query.strip():
        return {"answer": "Please ask a question.", "sources": [], "status": "empty_query"}

    # 1. Embed Query
    if "bge" in emb_config.get("model_name", "").lower():
        query_emb = embed_model.encode([f"Represent this sentence for searching relevant passages: {query}"])[0].tolist()
    else:
        query_emb = embed_model.encode([query])[0].tolist()

    # 2. Retrieve from ChromaDB
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=3,
        include=["documents", "metadatas"]
    )

    if not results['ids'][0]:
        return {"answer": "I could not find any relevant documents for that query.", "sources": []}

    # 3. Build Context & Sources
    context_str = ""
    sources = []

    for i in range(len(results['ids'][0])):
        meta = results['metadatas'][0][i]
        text = results['documents'][0][i]

        context_str += f"[Source {i+1}: {meta.get('title', 'Unknown')} | {meta.get('heading_path', 'Unknown')}]\n{text}\n\n"

        sources.append({
            "id": i + 1,
            "title": meta.get("title", "Unknown Document"),
            "heading_path": meta.get("heading_path", "General"),
            "snippet": text[:500] + "..." if len(text) > 500 else text,
            "doc_type": meta.get("doc_type", "Unknown"),
            "chunk_type": meta.get("chunk_type", "text")
        })

    # 4. Prompt LLM
    system_prompt = """You are an expert RBI regulatory compliance assistant. 
    Answer the user's question using ONLY the provided context.
    IMPORTANT: When you use a fact from a source, you MUST cite it inline using brackets like [1] or [2] matching the Source ID.
    If the answer is not in the context, say exactly: "I cannot find the answer in the provided RBI documents."
    Format your answer cleanly using Markdown."""

    user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}"

    # Count Input Tokens
    full_prompt = system_prompt + "\n" + user_prompt
    input_tokens = count_tokens(full_prompt)

    # 5. Generate Answer
    try:
        response = llm_client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=llm_config.get("temperature", 0.1),
            max_tokens=llm_config.get("max_tokens", 1024),
        )
        answer = response.choices[0].message.content

        # Count Output Tokens & Duration
        output_tokens = count_tokens(answer)
        duration_ms = int((time.time() - start_time) * 1000)

        # Write to Log File
        log_event({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "duration_ms": duration_ms,
            "model_used": llm_model,
            "sources_count": len(sources),
            "status": "success"
        })

    except Exception as e:
        duration_ms = int((time.time() - start_time) * 1000)
        log_event({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "total_tokens": input_tokens,
            "duration_ms": duration_ms,
            "model_used": llm_model,
            "status": "error",
            "error_message": str(e)
        })
        error_msg = f"⚠️ **System Error:** The AI model is currently unavailable or overloaded.\n\n*Error details: {str(e)}*"
        return {"answer": error_msg, "sources": sources}

    return {"answer": answer, "sources": sources}


@app.get("/api/stats")
def get_stats():
    """Returns total usage statistics from the log file."""
    if not LOG_FILE.exists():
        return {"total_calls": 0, "total_tokens": 0, "recent_calls": []}

    total_calls = 0
    total_tokens = 0
    calls = []

    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                total_calls += 1
                total_tokens += data.get("total_tokens", 0)
                calls.append(data)
            except Exception:
                continue

    return {
        "total_calls": total_calls,
        "total_tokens": total_tokens,
        "recent_calls": calls[-10:]
    }