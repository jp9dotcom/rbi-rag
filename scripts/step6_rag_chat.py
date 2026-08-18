import os
import sys
import yaml
import logging
from pathlib import Path
from dotenv import load_dotenv

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    from openai import OpenAI # OpenRouter uses the OpenAI SDK
except ImportError:
    logging.error("Missing dependencies. Run: pip install chromadb sentence-transformers openai python-dotenv")
    sys.exit(1)

# Load .env variables
load_dotenv()

# ------------------------------
# Logging & Config
# ------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RBI_RAG_Chat")

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"

def load_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_context(results):
    """Formats the retrieved chunks into a single context string for the LLM."""
    context_str = ""
    for i in range(len(results['ids'][0])):
        text = results['documents'][0][i]
        meta = results['metadatas'][0][i]
        
        context_str += f"[Source: {meta.get('title', 'Unknown')} | Section: {meta.get('heading_path', 'Unknown')}]\n"
        context_str += f"{text}\n\n"
        
    return context_str.strip()

def get_rag_prompt(context, question):
    """Strict production prompt for regulatory compliance."""
    return f"""You are an expert RBI regulatory compliance assistant. 
Your task is to answer the user's question using ONLY the provided context from RBI documents.

Rules:
1. If the answer is not in the context, say exactly: "I cannot find the answer in the provided RBI documents."
2. Do not make up rules, numbers, or clauses.
3. Always cite your sources at the end of your answer using the Document Title and Section provided in the context brackets.
4. Keep the answer concise, professional, and well-structured.

Context:
{context}

Question: {question}
"""

def main():
    config = load_config()
    emb_config = config.get("embedding", {})
    llm_config = config.get("llm", {})
    
    # Setup Embedding & Vector DB
    model_name = emb_config.get("model_name", "BAAI/bge-small-en-v1.5")
    db_path = BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")
    collection_name = emb_config.get("collection_name", "rbi_rag_chunks")

    logger.info("Loading models and connecting to Vector DB...")
    embed_model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=collection_name)

    # Setup OpenRouter LLM Client
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        logger.error("OPENROUTER_API_KEY not found in .env file!")
        sys.exit(1)
        
    llm_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_api_key,
        default_headers={
            "HTTP-Referer": "https://your-portfolio-website.com", # Optional: helps OpenRouter rank you
            "X-Title": "RBI RAG Assistant", # Optional
        }
    )
    llm_model = llm_config.get("model_name", "nvidia/nemotron-3-nano-30b-a3b:free")

    print("\n" + "="*80)
    print(f"🚀 RBI RAG ASSISTANT IS READY 🚀 (Model: {llm_model})")
    print("Ask questions about RBI policies, circulars, and guidelines.")
    print("Type 'exit' to quit.")
    print("="*80 + "\n")

    while True:
        try:
            query = input("👤 Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query: continue
        if query.lower() in ["exit", "quit", "q"]: break

        # 1. Embed Query
        if "bge" in model_name.lower():
            query_emb = embed_model.encode([f"Represent this sentence for searching relevant passages: {query}"])[0].tolist()
        else:
            query_emb = embed_model.encode([query])[0].tolist()

        # 2. Retrieve
        results = collection.query(query_embeddings=[query_emb], n_results=4, include=["documents", "metadatas"])
        
        if not results['ids'][0]:
            print("🤖 Assistant: I could not find any relevant documents for that query.\n")
            continue

        # 3. Build Context & Prompt
        context = build_context(results)
        prompt = get_rag_prompt(context, query)

        # 4. Generate Answer (Streaming)
        print("\n🤖 Assistant: ", end="", flush=True)
        
        try:
            stream = llm_client.chat.completions.create(
                model=llm_model,
                messages=[
                    {"role": "system", "content": "You are a strict, highly accurate RBI compliance AI."},
                    {"role": "user", "content": prompt}
                ],
                temperature=llm_config.get("temperature", 0.1),
                max_tokens=llm_config.get("max_tokens", 1024),
                stream=True
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    print(chunk.choices[0].delta.content, end="", flush=True)
                    
        except Exception as e:
            print(f"\n[Error generating response: {e}]")
            
        print("\n\n" + "-"*80 + "\n")

if __name__ == "__main__":
    main()