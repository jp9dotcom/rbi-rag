import logging
import sys
import yaml
from pathlib import Path

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:
    logging.error("Missing dependencies. Run: pip install chromadb sentence-transformers")
    sys.exit(1)

# ------------------------------
# Logging & Config
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RBI_RAG_Retrieval_Test")

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"

def load_config():
    if not CONFIG_FILE.exists():
        logger.error("Config file not found.")
        sys.exit(1)
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def print_separator():
    print("\n" + "="*80 + "\n")

def main():
    config = load_config()
    emb_config = config.get("embedding", {})
    
    model_name = emb_config.get("model_name", "BAAI/bge-small-en-v1.5")
    db_path = BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")
    collection_name = emb_config.get("collection_name", "rbi_rag_chunks")

    if not db_path.exists():
        logger.error(f"Vector database not found at {db_path}. Run step4 first.")
        sys.exit(1)

    logger.info(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)

    logger.info("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=collection_name)
    
    logger.info(f"Successfully loaded collection '{collection_name}' with {collection.count()} vectors.")

    print_separator()
    print("🤖 RBI RAG RETRIEVAL TESTING 🤖")
    print("Type your question and press Enter.")
    print("Type 'exit', 'quit', or 'q' to stop.")
    print_separator()

    while True:
        try:
            query = input("👤 Your Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query:
            continue
            
        if query.lower() in ["exit", "quit", "q"]:
            print("Exiting retrieval test...")
            break

        # PRODUCTION TIP: BGE models require a specific prefix for queries!
        if "bge" in model_name.lower():
            query_for_embedding = f"Represent this sentence for searching relevant passages: {query}"
        else:
            query_for_embedding = query

        query_embedding = model.encode([query_for_embedding])[0].tolist()

        # Query ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3, # Top 3 chunks
            include=["documents", "metadatas", "distances"]
        )

        print_separator()
        print(f"🔍 TOP 3 RETRIEVED CHUNKS FOR: '{query}'")
        print_separator()

        if not results or not results['ids'][0]:
            print("No results found.")
        else:
            for i in range(len(results['ids'][0])):
                text = results['documents'][0][i]
                metadata = results['metadatas'][0][i]
                # ChromaDB uses L2 distance by default (Lower is better)
                distance = results['distances'][0][i] 

                print(f"--- RESULT {i+1} (Distance: {distance:.4f}) ---")
                print(f"📄 Document: {metadata.get('title', 'N/A')}")
                print(f"📑 Section:  {metadata.get('heading_path', 'N/A')}")
                print(f"🏷️ Topic:    {metadata.get('topic', 'N/A')}")
                print(f"📊 Type:     {metadata.get('chunk_type', 'N/A')}")
                print("-" * 40)
                
                # Truncate text for terminal display if it's too long
                display_text = text if len(text) < 600 else text[:600] + "\n... [TRUNCATED] ..."
                print(f"Text:\n{display_text}\n")
                
        print_separator()

if __name__ == "__main__":
    main()