import json
import logging
import sys
import yaml
from pathlib import Path
from tqdm import tqdm

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:
    logging.error("Missing dependencies. Run: pip install chromadb sentence-transformers")
    sys.exit(1)

# ------------------------------
# Logging
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RBI_RAG_Indexing")


# ------------------------------
# Paths & Config
# ------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks" / "chunks.jsonl"


def load_config():
    if not CONFIG_FILE.exists():
        logger.error("Config file not found.")
        sys.exit(1)
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_chunks():
    if not CHUNKS_FILE.exists():
        logger.error("Chunks file not found. Run Step 3 first.")
        sys.exit(1)
        
    chunks = []
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def main():
    config = load_config()
    emb_config = config.get("embedding", {})
    
    model_name = emb_config.get("model_name", "BAAI/bge-small-en-v1.5")
    batch_size = emb_config.get("batch_size", 32)
    db_path = BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")
    collection_name = emb_config.get("collection_name", "rbi_rag_chunks")

    # Ensure DB directory exists
    db_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading chunks from {CHUNKS_FILE}...")
    chunks = load_chunks()
    logger.info(f"Loaded {len(chunks)} chunks.")

    # Initialize Embedding Model
    logger.info(f"Loading embedding model: {model_name}...")
    logger.info("(This may download ~100MB on the first run)")
    model = SentenceTransformer(model_name)

    # Initialize Vector Database
    logger.info("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=str(db_path))
    
    # Create or get collection
    collection = client.get_or_create_collection(name=collection_name)

    logger.info("Starting indexing process...")
    
    # Process in batches
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(chunks), batch_size), desc="Indexing Batches", total=total_batches):
        batch = chunks[i : i + batch_size]
        
        # Prepare data
        ids = [chunk["chunk_id"] for chunk in batch]
        documents = [chunk["text"] for chunk in batch]
        
        # Generate Embeddings
        embeddings = model.encode(documents).tolist()
        
        # Prepare Metadata (ChromaDB requires simple types: str, int, float, bool)
        metadatas = []
        for chunk in batch:
            metadatas.append({
                "doc_id": chunk.get("doc_id", ""),
                "title": chunk.get("title", "") or "",
                "topic": ", ".join(chunk.get("topic", [])), # Convert list to string
                "doc_type": chunk.get("doc_type", "") or "",
                "heading_path": chunk.get("heading_path", "") or "",
                "chunk_type": chunk.get("chunk_type", "text"),
                "char_count": chunk.get("char_count", 0)
            })

        # Upsert into Vector DB
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    # Final Verification
    total_vectors = collection.count()
    
    logger.info("=" * 60)
    logger.info("INDEXING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total chunks processed: {len(chunks)}")
    logger.info(f"Total vectors in database: {total_vectors}")
    logger.info(f"Vector DB saved to: {db_path}")
    logger.info("Next step: Step 5: Retrieval Testing")


if __name__ == "__main__":
    main()