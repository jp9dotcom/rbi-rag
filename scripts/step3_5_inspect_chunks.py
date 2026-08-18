import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks" / "chunks.jsonl"

def load_chunks():
    chunks = []
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks

def print_chunk(chunk, index):
    print(f"\n{'='*60}")
    print(f"SAMPLE {index} | Type: {chunk['chunk_type'].upper()}")
    print(f"{'='*60}")
    print(f"Doc: {chunk['title']}")
    print(f"Section: {chunk['heading_path']}")
    print(f"Size: {chunk['char_count']} chars")
    print("-" * 60)
    
    text = chunk['text']
    # Show start and end to check for broken sentences
    if len(text) > 600:
        print(text[:400])
        print("\n... [MIDDLE TRUNCATED] ...\n")
        print(text[-200:])
    else:
        print(text)

def main():
    chunks = load_chunks()
    
    text_chunks = [c for c in chunks if c['chunk_type'] == 'text']
    table_chunks = [c for c in chunks if c['chunk_type'] == 'table']
    
    print(f"Total Chunks: {len(chunks)}")
    print(f"Text Chunks: {len(text_chunks)}")
    print(f"Table Chunks: {len(table_chunks)}")
    
    # Inspect 3 random text chunks
    print("\n>>> INSPECTING RANDOM TEXT CHUNKS...")
    for i, chunk in enumerate(random.sample(text_chunks, min(3, len(text_chunks))), 1):
        print_chunk(chunk, i)
        
    # Inspect 1 random table chunk
    if table_chunks:
        print("\n>>> INSPECTING RANDOM TABLE CHUNK...")
        print_chunk(random.choice(table_chunks), "TABLE")

if __name__ == "__main__":
    main()