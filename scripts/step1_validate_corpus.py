import hashlib
import json
import csv
import sys
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from tqdm import tqdm

try:
    import fitz  # PyMuPDF
except ImportError:
    print("PyMuPDF is not installed.")
    print("Run: pip install pymupdf")
    sys.exit(1)


# ------------------------------
# Configuration
# ------------------------------

RAW_PDF_DIR = Path("data/raw/manual_pdfs")
MANIFEST_DIR = Path("data/manifests")
REPORT_DIR = Path("data/reports")
METADATA_DIR = Path("data/metadata")

MANIFEST_FILE = MANIFEST_DIR / "corpus_manifest.jsonl"
REPORT_FILE = REPORT_DIR / "step1_validation_report.json"
METADATA_TEMPLATE_FILE = METADATA_DIR / "documents.csv"

MIN_TEXT_CHARS = 200


# ------------------------------
# Setup
# ------------------------------

def ensure_directories():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------
# Utilities
# ------------------------------

def sha256_file(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()

    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)

    return hasher.hexdigest()


def is_real_pdf(file_path: Path) -> bool:
    """
    Real PDF files usually start with:
    %PDF-
    """
    try:
        with file_path.open("rb") as f:
            header = f.read(5)
        return header == b"%PDF-"
    except Exception:
        return False


def analyze_pdf(file_path: Path):
    result = {
        "page_count": 0,
        "text_length": 0,
        "error": None,
    }

    try:
        doc = fitz.open(str(file_path))
        result["page_count"] = doc.page_count

        text_parts = []

        for page in doc:
            try:
                text_parts.append(page.get_text("text"))
            except Exception:
                continue

        doc.close()

        full_text = "\n".join(text_parts)
        result["text_length"] = len(full_text.strip())

    except Exception as e:
        result["error"] = str(e)

    return result


def create_metadata_template(records):
    """
    Creates a metadata CSV template if it does not exist.

    Production RAG should not rely only on file names.
    We need document-level metadata for citations and filtering.
    """
    if METADATA_TEMPLATE_FILE.exists():
        return False

    with METADATA_TEMPLATE_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "file_name",
            "title",
            "source_url",
            "doc_type",
            "doc_date",
            "topic",
            "notes",
        ])

        for record in records:
            writer.writerow([
                record["file_name"],
                record["file_name"].replace(".pdf", "").replace("_", " "),
                "",
                "",
                "",
                "",
                "",
            ])

    return True


# ------------------------------
# Main validation pipeline
# ------------------------------

def main():
    ensure_directories()

    if not RAW_PDF_DIR.exists():
        print(f"Raw PDF directory not found: {RAW_PDF_DIR}")
        sys.exit(1)

    pdf_paths = sorted(RAW_PDF_DIR.glob("*.pdf"))

    if not pdf_paths:
        print(f"No PDF files found in: {RAW_PDF_DIR}")
        print("Please place your manually downloaded RBI PDFs there.")
        sys.exit(1)

    print(f"Found {len(pdf_paths)} PDF files.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records = []

    for file_path in tqdm(pdf_paths, desc="Validating PDFs", unit="file"):
        issues = []

        file_name = file_path.name
        size_bytes = file_path.stat().st_size

        real_pdf = is_real_pdf(file_path)

        if not real_pdf:
            issues.append("not_a_real_pdf")

        file_hash = sha256_file(file_path)

        if real_pdf:
            analysis = analyze_pdf(file_path)
        else:
            analysis = {
                "page_count": 0,
                "text_length": 0,
                "error": "File does not have valid PDF header.",
            }

        if analysis["error"]:
            issues.append("parse_error")

        if analysis["page_count"] == 0:
            issues.append("zero_pages")

        if analysis["text_length"] < MIN_TEXT_CHARS:
            issues.append("possible_scanned_or_empty_pdf")

        record = {
            "run_id": run_id,
            "doc_id": file_hash[:16],
            "file_name": file_name,
            "file_path": str(file_path),
            "sha256": file_hash,
            "size_bytes": size_bytes,
            "page_count": analysis["page_count"],
            "text_length": analysis["text_length"],
            "has_text": analysis["text_length"] >= MIN_TEXT_CHARS,
            "is_pdf": real_pdf,
            "source_type": "manual_download",
            "source_url": None,
            "title": None,
            "doc_type": None,
            "doc_date": None,
            "topic": None,
            "issues": issues,
            "status": "ok" if not issues else "warning",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        records.append(record)

    # Detect duplicate files by content hash
    hash_to_files = defaultdict(list)

    for record in records:
        hash_to_files[record["sha256"]].append(record["file_name"])

    duplicates = {
        file_hash: files
        for file_hash, files in hash_to_files.items()
        if len(files) > 1
    }

    duplicate_file_names = set()

    for files in duplicates.values():
        duplicate_file_names.update(files)

    # Update duplicate status
    for record in records:
        if record["file_name"] in duplicate_file_names:
            record["issues"].append("duplicate_content")

        if "parse_error" in record["issues"] or "not_a_real_pdf" in record["issues"]:
            record["status"] = "error"
        elif record["issues"]:
            record["status"] = "warning"
        else:
            record["status"] = "ok"

    # Write corpus manifest
    with MANIFEST_FILE.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Create report
    total_files = len(records)
    ok_files = sum(1 for r in records if r["status"] == "ok")
    warning_files = sum(1 for r in records if r["status"] == "warning")
    error_files = sum(1 for r in records if r["status"] == "error")
    total_pages = sum(r["page_count"] for r in records)
    total_text_chars = sum(r["text_length"] for r in records)

    report = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_pdf_directory": str(RAW_PDF_DIR),
        "total_files": total_files,
        "ok_files": ok_files,
        "warning_files": warning_files,
        "error_files": error_files,
        "duplicate_groups": duplicates,
        "total_pages": total_pages,
        "total_text_characters": total_text_chars,
        "manifest_file": str(MANIFEST_FILE),
        "metadata_template_file": str(METADATA_TEMPLATE_FILE),
        "records": records,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Create metadata template if missing
    metadata_created = create_metadata_template(records)

    # Print summary
    print("\n" + "=" * 60)
    print("CORPUS VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"Total PDF files found: {total_files}")
    print(f"OK files: {ok_files}")
    print(f"Warning files: {warning_files}")
    print(f"Error files: {error_files}")
    print(f"Duplicate groups: {len(duplicates)}")
    print(f"Total pages: {total_pages}")
    print(f"Total extracted text characters during validation: {total_text_chars}")
    print("\nManifest written to:")
    print(MANIFEST_FILE)
    print("\nReport written to:")
    print(REPORT_FILE)

    if metadata_created:
        print("\nMetadata template created:")
        print(METADATA_TEMPLATE_FILE)
        print("\nIMPORTANT:")
        print("Open data/metadata/documents.csv and fill in:")
        print("- title")
        print("- source_url")
        print("- doc_type")
        print("- doc_date")
        print("- topic")
    else:
        print("\nMetadata file already exists:")
        print(METADATA_TEMPLATE_FILE)

    # Show problematic files
    problem_files = [
        record
        for record in records
        if record["status"] in ["warning", "error"]
    ]

    if problem_files:
        print("\nFiles needing attention:")
        for record in problem_files:
            print("-" * 60)
            print(f"File: {record['file_name']}")
            print(f"Status: {record['status']}")
            print(f"Issues: {', '.join(record['issues'])}")
    else:
        print("\nAll files passed basic validation.")

    print("\nNext step:")
    print("1. Fill metadata in data/metadata/documents.csv")
    print("2. Then we will run Step 2: production extraction.")


if __name__ == "__main__":
    main()