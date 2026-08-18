import json
import re
import logging
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


# ------------------------------
# Logging
# ------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger("RBI_RAG_Markdown_QA")


# ------------------------------
# Paths
# ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EXTRACTION_MANIFEST_FILE = BASE_DIR / "data" / "manifests" / "extraction_manifest.jsonl"
REPORT_FILE = BASE_DIR / "data" / "reports" / "step2_5_markdown_quality_report.json"


# ------------------------------
# Helpers
# ------------------------------

def count_table_blocks(text: str) -> int:
    in_table = False
    table_block_count = 0

    for line in text.splitlines():
        is_table_line = line.strip().startswith("|")

        if is_table_line and not in_table:
            table_block_count += 1
            in_table = True
        elif not is_table_line:
            in_table = False

    return table_block_count


def analyze_markdown_file(file_path: Path):
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    text = text.strip()

    lines = text.splitlines()
    stripped_lines = [line.strip() for line in lines if line.strip()]

    char_count = len(text)
    line_count = len(lines)

    heading_count = len(re.findall(r"(?m)^#{1,6}\s+", text))

    table_line_count = sum(
        1
        for line in stripped_lines
        if line.startswith("|")
    )

    table_block_count = count_table_blocks(text)

    # Detect repeated short lines, often headers/footers/watermarks
    repeated_line_counter = Counter(
        line
        for line in stripped_lines
        if 5 <= len(line) <= 120
    )

    repeated_lines = [
        {"line": line, "count": count}
        for line, count in repeated_line_counter.items()
        if count >= 10
    ][:5]

    issues = []

    if char_count < 200:
        issues.append("empty_or_too_short")

    if heading_count == 0:
        issues.append("no_headings_detected")

    if table_line_count > 0 and table_block_count == 0:
        issues.append("table_lines_but_no_table_blocks")

    if repeated_lines:
        issues.append("possible_repeated_header_footer")

    if "empty_or_too_short" in issues:
        status = "failed"
    elif issues:
        status = "warning"
    else:
        status = "ok"

    preview = text[:300].replace("\n", " ")

    return {
        "file_path": str(file_path),
        "status": status,
        "issues": issues,
        "char_count": char_count,
        "line_count": line_count,
        "heading_count": heading_count,
        "table_line_count": table_line_count,
        "table_block_count": table_block_count,
        "repeated_lines": repeated_lines,
        "preview": preview,
    }


def load_extraction_manifest():
    if not EXTRACTION_MANIFEST_FILE.exists():
        logger.error(f"Extraction manifest not found: {EXTRACTION_MANIFEST_FILE}")
        logger.error("Run step2_extract_documents.py first.")
        raise SystemExit(1)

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

    return records


# ------------------------------
# Main
# ------------------------------

def main():
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    extraction_records = load_extraction_manifest()

    results = []

    for record in extraction_records:
        if not record.get("extraction_success"):
            continue

        markdown_path = Path(record.get("output_markdown_path", ""))

        result_base = {
            "doc_id": record.get("doc_id"),
            "file_name": record.get("file_name"),
            "title": record.get("title"),
            "markdown_path": str(markdown_path),
        }

        if not markdown_path.exists():
            result_base.update({
                "status": "failed",
                "issues": ["markdown_file_missing"],
                "char_count": 0,
                "line_count": 0,
                "heading_count": 0,
                "table_line_count": 0,
                "table_block_count": 0,
                "repeated_lines": [],
                "preview": "",
            })
            results.append(result_base)
            continue

        analysis = analyze_markdown_file(markdown_path)
        result_base.update(analysis)
        results.append(result_base)

    total_documents = len(results)
    ok_documents = sum(1 for r in results if r["status"] == "ok")
    warning_documents = sum(1 for r in results if r["status"] == "warning")
    failed_documents = sum(1 for r in results if r["status"] == "failed")

    total_chars = sum(r["char_count"] for r in results)
    total_headings = sum(r["heading_count"] for r in results)
    total_table_blocks = sum(r["table_block_count"] for r in results)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": total_documents,
        "ok_documents": ok_documents,
        "warning_documents": warning_documents,
        "failed_documents": failed_documents,
        "total_chars": total_chars,
        "total_headings": total_headings,
        "total_table_blocks": total_table_blocks,
        "results": results,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("=" * 60)
    logger.info("MARKDOWN QUALITY SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total documents checked: {total_documents}")
    logger.info(f"OK: {ok_documents}")
    logger.info(f"Warnings: {warning_documents}")
    logger.info(f"Failed: {failed_documents}")
    logger.info(f"Total characters: {total_chars}")
    logger.info(f"Total headings detected: {total_headings}")
    logger.info(f"Total table blocks detected: {total_table_blocks}")
    logger.info(f"Report written to: {REPORT_FILE}")

    problem_documents = [
        result
        for result in results
        if result["status"] in ["warning", "failed"]
    ]

    if problem_documents:
        logger.info("")
        logger.info("Documents needing attention:")

        for result in problem_documents:
            logger.info("-" * 60)
            logger.info(f"File: {result['file_name']}")
            logger.info(f"Status: {result['status']}")
            logger.info(f"Issues: {', '.join(result['issues'])}")
    else:
        logger.info("")
        logger.info("All Markdown files passed basic quality checks.")

    logger.info("")
    logger.info("Next step:")
    logger.info("If Markdown looks good, run Step 3: chunking.")


if __name__ == "__main__":
    main()