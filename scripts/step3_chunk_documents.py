import json
import re
import sys
import logging
from pathlib import Path
from datetime import datetime, timezone

try:
    import yaml
except ImportError:
    yaml = None


# ------------------------------
# Logging
# ------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger("RBI_RAG_Chunking")


# ------------------------------
# Paths
# ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"

EXTRACTION_MANIFEST_FILE = BASE_DIR / "data" / "manifests" / "extraction_manifest.jsonl"

CHUNK_DIR = BASE_DIR / "data" / "processed" / "chunks"
CHUNKS_FILE = CHUNK_DIR / "chunks.jsonl"

REPORT_FILE = BASE_DIR / "data" / "reports" / "step3_chunking_report.json"


# ------------------------------
# Default chunking config
# ------------------------------

DEFAULT_CHUNKING_CONFIG = {
    "max_chunk_chars": 2500,
    "overlap_chars": 200,
    "min_chunk_chars": 80,
}


def load_chunking_config():
    config = dict(DEFAULT_CHUNKING_CONFIG)

    if yaml is None:
        logger.warning("PyYAML not installed. Using default chunking config.")
        return config

    if not CONFIG_FILE.exists():
        logger.warning(f"Config file not found: {CONFIG_FILE}. Using defaults.")
        return config

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}

        chunking_config = yaml_config.get("chunking", {})
        config.update(chunking_config)

    except Exception as e:
        logger.warning(f"Could not load config: {e}. Using defaults.")

    return config


# ------------------------------
# Utilities
# ------------------------------

def normalize_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [str(value)]


# ------------------------------
# Splitting functions
# ------------------------------

def split_text_into_chunks(text: str, max_chars: int, overlap_chars: int):
    text = text.strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        # If one paragraph itself is too large, split it harder
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""

            lines = paragraph.splitlines()
            line_bucket = []

            for line in lines:
                candidate = "\n".join(line_bucket + [line]).strip()

                if len(candidate) <= max_chars:
                    line_bucket.append(line)
                else:
                    if line_bucket:
                        chunks.append("\n".join(line_bucket).strip())

                    if len(line) > max_chars:
                        step = max(max_chars - overlap_chars, 100)

                        for i in range(0, len(line), step):
                            chunk_part = line[i:i + max_chars].strip()
                            if chunk_part:
                                chunks.append(chunk_part)

                        line_bucket = []
                    else:
                        line_bucket = [line]

            if line_bucket:
                chunks.append("\n".join(line_bucket).strip())

            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())

            overlap_text = current[-overlap_chars:].strip() if overlap_chars and current else ""

            if overlap_text:
                current = f"{overlap_text}\n\n{paragraph}".strip()
            else:
                current = paragraph

            if len(current) > max_chars:
                current = current[:max_chars]

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk.strip()]


def split_table_into_chunks(table_text: str, max_chars: int):
    table_text = table_text.strip()

    if not table_text:
        return []

    if len(table_text) <= max_chars:
        return [table_text]

    lines = table_text.splitlines()

    header_lines = []
    for line in lines:
        if line.strip().startswith("|"):
            header_lines.append(line)
            if len(header_lines) >= 2:
                break
        else:
            break

    chunks = []
    current = []

    for idx, line in enumerate(lines):
        candidate = current + [line]

        if len("\n".join(candidate).strip()) > max_chars and current:
            chunks.append("\n".join(current).strip())

            if header_lines and idx >= len(header_lines):
                current = header_lines[:]
            else:
                current = []

        current.append(line)

    if current:
        chunks.append("\n".join(current).strip())

    return [chunk for chunk in chunks if chunk.strip()]


# ------------------------------
# Markdown block parsing
# ------------------------------

def parse_markdown_blocks(markdown_text: str):
    blocks = []
    heading_stack = []
    current_lines = []
    current_type = "text"

    def flush():
        nonlocal current_lines, current_type

        content = "\n".join(current_lines).strip()

        if content:
            blocks.append({
                "heading_path": [heading for heading in heading_stack if heading],
                "type": current_type,
                "content": content,
            })

        current_lines = []
        current_type = "text"

    for line in markdown_text.splitlines():
        stripped = line.strip()

        heading_match = re.match(r"^(#{1,6})\s+(.*)", stripped)

        if heading_match:
            flush()

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()

            heading_stack = heading_stack[:level - 1]
            heading_stack.append(title)

            continue

        is_table_line = stripped.startswith("|")

        if is_table_line:
            if current_type != "table":
                flush()
                current_type = "table"

            current_lines.append(line)

        else:
            if current_type == "table":
                flush()
                current_type = "text"

            current_lines.append(line)

    flush()

    return blocks


# ------------------------------
# Manifest loading
# ------------------------------

def load_extraction_manifest():
    if not EXTRACTION_MANIFEST_FILE.exists():
        logger.error(f"Extraction manifest not found: {EXTRACTION_MANIFEST_FILE}")
        logger.error("Run step2_extract_documents.py first.")
        sys.exit(1)

    records = []

    with EXTRACTION_MANIFEST_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
                records.append(record)
            except Exception as e:
                logger.warning(f"Skipping invalid manifest line: {e}")

    successful_records = [
        record
        for record in records
        if record.get("extraction_success") and record.get("output_markdown_path")
    ]

    if not successful_records:
        logger.error("No successfully extracted documents found.")
        sys.exit(1)

    return successful_records


# ------------------------------
# Main
# ------------------------------

def main():
    config = load_chunking_config()

    max_chunk_chars = int(config.get("max_chunk_chars", 2500))
    overlap_chars = int(config.get("overlap_chars", 200))
    min_chunk_chars = int(config.get("min_chunk_chars", 80))

    logger.info("Chunking config:")
    logger.info(f"max_chunk_chars: {max_chunk_chars}")
    logger.info(f"overlap_chars: {overlap_chars}")
    logger.info(f"min_chunk_chars: {min_chunk_chars}")

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    extraction_records = load_extraction_manifest()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    all_chunks = []
    total_documents_processed = 0

    logger.info(f"Found {len(extraction_records)} extracted documents.")

    for record in extraction_records:
        markdown_path = Path(record["output_markdown_path"])

        if not markdown_path.exists():
            logger.warning(f"Markdown file not found: {markdown_path}")
            continue

        total_documents_processed += 1

        logger.info(f"Chunking: {record['file_name']}")

        markdown_text = markdown_path.read_text(encoding="utf-8", errors="ignore")
        markdown_text = normalize_markdown(markdown_text)

        blocks = parse_markdown_blocks(markdown_text)

        doc_chunk_count = 0

        for block in blocks:
            heading_path_list = block.get("heading_path", [])
            heading_path = " > ".join(heading_path_list)

            block_content = block.get("content", "")
            block_type = block.get("type", "text")

            if block_type == "table":
                parts = split_table_into_chunks(
                    block_content,
                    max_chars=max_chunk_chars,
                )
            else:
                parts = split_text_into_chunks(
                    block_content,
                    max_chars=max_chunk_chars,
                    overlap_chars=overlap_chars,
                )

            for part in parts:
                part = part.strip()

                if not part:
                    continue

                if heading_path:
                    full_text = f"Section: {heading_path}\n\n{part}"
                else:
                    full_text = part

                if len(full_text) < min_chunk_chars:
                    continue

                doc_chunk_count += 1

                chunk_id = f"{record['doc_id']}_{doc_chunk_count:04d}"

                chunk_record = {
                    "run_id": run_id,
                    "chunk_id": chunk_id,
                    "doc_id": record["doc_id"],
                    "file_name": record["file_name"],
                    "title": record.get("title"),
                    "source_url": record.get("source_url"),
                    "doc_type": record.get("doc_type"),
                    "doc_date": record.get("doc_date"),
                    "topic": as_list(record.get("topic")),
                    "heading_path": heading_path,
                    "chunk_type": block_type,
                    "source_pdf_path": record.get("source_pdf_path"),
                    "source_markdown_path": str(markdown_path),
                    "text": full_text,
                    "char_count": len(full_text),
                    "approx_tokens": estimate_tokens(full_text),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }

                all_chunks.append(chunk_record)

        logger.info(f"Created {doc_chunk_count} chunks from {record['file_name']}")

    # Write chunks
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # Report
    total_chunks = len(all_chunks)

    if total_chunks > 0:
        char_counts = [chunk["char_count"] for chunk in all_chunks]
        average_chunk_chars = sum(char_counts) / total_chunks
        min_chunk_chars_actual = min(char_counts)
        max_chunk_chars_actual = max(char_counts)
    else:
        average_chunk_chars = 0
        min_chunk_chars_actual = 0
        max_chunk_chars_actual = 0

    chunks_by_type = {}

    for chunk in all_chunks:
        chunk_type = chunk["chunk_type"]
        chunks_by_type[chunk_type] = chunks_by_type.get(chunk_type, 0) + 1

    report = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents_processed": total_documents_processed,
        "total_chunks": total_chunks,
        "average_chunk_chars": average_chunk_chars,
        "min_chunk_chars": min_chunk_chars_actual,
        "max_chunk_chars": max_chunk_chars_actual,
        "chunks_by_type": chunks_by_type,
        "chunks_file": str(CHUNKS_FILE),
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("=" * 60)
    logger.info("CHUNKING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Documents processed: {total_documents_processed}")
    logger.info(f"Total chunks created: {total_chunks}")
    logger.info(f"Average chunk size: {average_chunk_chars:.2f} chars")
    logger.info(f"Min chunk size: {min_chunk_chars_actual} chars")
    logger.info(f"Max chunk size: {max_chunk_chars_actual} chars")
    logger.info(f"Chunks by type: {chunks_by_type}")
    logger.info(f"Chunks written to: {CHUNKS_FILE}")
    logger.info(f"Report written to: {REPORT_FILE}")

    logger.info("Next step: Embedding chunks and storing them in a vector database.")


if __name__ == "__main__":
    main()