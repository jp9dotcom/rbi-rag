import gc
import json
import csv
import sys
import yaml
import logging
from pathlib import Path
from datetime import datetime, timezone
from tqdm import tqdm

# ------------------------------
# Production Logging Setup
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RBI_RAG_Extraction")


# ------------------------------
# Configuration & Paths
# ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"

RAW_PDF_DIR = BASE_DIR / "data/raw/manual_pdfs"
MANIFEST_FILE = BASE_DIR / "data/manifests/corpus_manifest.jsonl"
METADATA_FILE = BASE_DIR / "data/metadata/documents.csv"

OUTPUT_DIR = BASE_DIR / "data/processed/markdown"
EXTRACTION_MANIFEST_FILE = BASE_DIR / "data/manifests/extraction_manifest.jsonl"
EXTRACTION_REPORT_FILE = BASE_DIR / "data/reports/step2_extraction_report.json"

MIN_MARKDOWN_CHARS = 100


def load_config():
    if not CONFIG_FILE.exists():
        logger.error(f"Configuration file not found at {CONFIG_FILE}")
        sys.exit(1)
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_directories():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTION_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    EXTRACTION_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------
# Extraction Strategies
# ------------------------------

def get_extractor(config):
    """
    Factory function that returns the correct extraction function
    based on the pipeline configuration.
    """
    engine_name = config["extraction"]["engine"].lower()
    logger.info(f"Initializing extraction engine: {engine_name}")

    if engine_name == "pymupdf4llm":
        try:
            import pymupdf4llm
        except ImportError:
            logger.error("pymupdf4llm is not installed. Run: pip install pymupdf4llm")
            sys.exit(1)

        def extract_func(pdf_path):
            # pymupdf4llm is extremely fast and stable
            return pymupdf4llm.to_markdown(str(pdf_path))
        
        return extract_func

    elif engine_name == "docling":
        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        except ImportError:
            logger.error("Docling is not installed. Run: pip install docling")
            sys.exit(1)

        # Configure Docling based on YAML settings
        docling_conf = config["extraction"].get("docling", {})
        do_ocr = docling_conf.get("do_ocr", False)
        table_mode_str = docling_conf.get("table_mode", "fast").upper()
        
        pipeline_options = PdfPipelineOptions(
            do_ocr=do_ocr,
            do_table_structure=True,
        )
        
        # Set table mode dynamically
        if hasattr(TableFormerMode, table_mode_str):
            pipeline_options.table_structure_options.mode = getattr(TableFormerMode, table_mode_str)
        else:
            pipeline_options.table_structure_options.mode = TableFormerMode.FAST

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        def extract_func(pdf_path):
            result = converter.convert(str(pdf_path))
            return result.document.export_to_markdown()

        return extract_func

    else:
        logger.error(f"Unknown extraction engine: {engine_name}")
        sys.exit(1)


# ------------------------------
# Data Loading Utilities
# ------------------------------

def load_corpus_manifest():
    if not MANIFEST_FILE.exists():
        logger.error(f"Corpus manifest not found: {MANIFEST_FILE}")
        sys.exit(1)

    records = []
    with MANIFEST_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_metadata():
    metadata = {}
    if not METADATA_FILE.exists():
        return metadata

    with METADATA_FILE.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = row.get("file_name", "").strip()
            if file_name:
                raw_topic = row.get("topic", "").strip()
                if "|" in raw_topic:
                    topics = [t.strip() for t in raw_topic.split("|") if t.strip()]
                elif "," in raw_topic:
                    topics = [t.strip() for t in raw_topic.split(",") if t.strip()]
                else:
                    topics = [raw_topic] if raw_topic else []

                metadata[file_name] = {
                    "title": row.get("title", "").strip() or None,
                    "source_url": row.get("source_url", "").strip() or None,
                    "doc_type": row.get("doc_type", "").strip() or None,
                    "doc_date": row.get("doc_date", "").strip() or None,
                    "topic": topics,
                    "notes": row.get("notes", "").strip() or None,
                }
    return metadata


# ------------------------------
# Main Execution
# ------------------------------

def main():
    config = load_config()
    ensure_directories()

    logger.info("Loading corpus manifest...")
    corpus_records = load_corpus_manifest()

    logger.info("Loading metadata...")
    metadata = load_metadata()

    valid_records = [r for r in corpus_records if r["status"] == "ok"]
    if not valid_records:
        logger.error("No valid records found in manifest.")
        sys.exit(1)

    # Get the configured extraction function
    extract_pdf = get_extractor(config)

    extraction_records = []
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    logger.info(f"Starting extraction of {len(valid_records)} documents...")
    
    for record in tqdm(valid_records, desc="Extracting PDFs", unit="doc"):
        file_name = record["file_name"]
        pdf_path = Path(record["file_path"])
        doc_metadata = metadata.get(file_name, {})

        try:
            markdown_text = extract_pdf(pdf_path)
            char_count = len(markdown_text.strip())
            error = None
            success = True
        except Exception as e:
            markdown_text = None
            char_count = 0
            error = str(e)
            success = False
            logger.error(f"Failed to extract {file_name}: {error}")

        output_file = OUTPUT_DIR / f"{pdf_path.stem}.md"

        extraction_record = {
            "run_id": run_id,
            "doc_id": record["doc_id"],
            "file_name": file_name,
            "source_pdf_path": str(pdf_path),
            "output_markdown_path": str(output_file),
            "title": doc_metadata.get("title") or pdf_path.stem.replace("_", " "),
            "source_url": doc_metadata.get("source_url"),
            "doc_type": doc_metadata.get("doc_type"),
            "doc_date": doc_metadata.get("doc_date"),
            "topic": doc_metadata.get("topic", []),
            "page_count": record["page_count"],
            "extraction_char_count": char_count,
            "extraction_success": success,
            "extraction_error": error,
            "has_sufficient_text": char_count >= MIN_MARKDOWN_CHARS,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
        }

        if markdown_text:
            output_file.write_text(markdown_text, encoding="utf-8")

        extraction_records.append(extraction_record)
        
        # Production hygiene: clear memory after heavy operations
        gc.collect() 

    # Write manifests and reports
    with EXTRACTION_MANIFEST_FILE.open("w", encoding="utf-8") as f:
        for record in extraction_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    successful = sum(1 for r in extraction_records if r["extraction_success"])
    failed = sum(1 for r in extraction_records if not r["extraction_success"])
    total_chars = sum(r["extraction_char_count"] for r in extraction_records)

    report = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(extraction_records),
        "successful_extractions": successful,
        "failed_extractions": failed,
        "total_markdown_characters": total_chars,
        "output_directory": str(OUTPUT_DIR),
        "records": extraction_records,
    }

    EXTRACTION_REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("=" * 60)
    logger.info("EXTRACTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Successful: {successful} / {len(extraction_records)}")
    logger.info(f"Total markdown characters: {total_chars}")
    logger.info(f"Markdown files saved to: {OUTPUT_DIR}")

    if failed > 0:
        logger.warning("Some documents failed extraction. Check report for details.")

    logger.info("Next step: Step 3: Clause-aware chunking")


if __name__ == "__main__":
    main()