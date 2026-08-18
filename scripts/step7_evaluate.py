import json
import time
import yaml
import chromadb
from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer

# ------------------------------
# Paths & Config
# ------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"
EVAL_DIR = BASE_DIR / "data" / "eval"
EVAL_FILE = EVAL_DIR / "eval_questions.jsonl"
REPORT_FILE = BASE_DIR / "data" / "reports" / "step7_evaluation_report.json"

# ------------------------------
# Golden Evaluation Set (15 questions covering your 12 documents)
# ------------------------------
EVAL_QUESTIONS = [
    {"question": "What are the rules for cryptographic controls in AIFIs?", "expected_doc": "Cybersecurity", "expected_keywords": ["key length", "cipher suites", "protocols"]},
    {"question": "What should the Cyber Crisis Management Plan cover?", "expected_doc": "Cybersecurity", "expected_keywords": ["detection", "containment", "recovery"]},
    {"question": "How should customers be educated about cybersecurity risks?", "expected_doc": "Cybersecurity", "expected_keywords": ["phishing", "credentials", "otp"]},
    {"question": "What are the eligibility norms for statutory auditors?", "expected_doc": "Statutory Audit", "expected_keywords": ["eligibility", "partners", "chartered"]},
    {"question": "How should assets be classified and provisioned?", "expected_doc": "Asset Classification", "expected_keywords": ["provisioning", "npa", "classification"]},
    {"question": "What is the capital charge for credit risk under the standardised approach?", "expected_doc": "Capital Charge", "expected_keywords": ["capital charge", "credit risk", "standardised"]},
    {"question": "What are the directions for the compliance function in banks?", "expected_doc": "Compliance Function", "expected_keywords": ["compliance", "policy", "bank"]},
    {"question": "What is the role of the internal audit function?", "expected_doc": "Internal Audit", "expected_keywords": ["internal audit", "audit", "risk"]},
    {"question": "What are the concurrent audit directions for commercial banks?", "expected_doc": "Concurrent Audit", "expected_keywords": ["concurrent audit", "audit", "bank"]},
    {"question": "What security controls apply to internet banking?", "expected_doc": "Digital Payment Security", "expected_keywords": ["authentication", "internet banking", "security"]},
    {"question": "What is the framework for fraud risk management?", "expected_doc": "Fraud Risk Management", "expected_keywords": ["fraud", "risk", "management"]},
    {"question": "What are the prudential norms for declaration of dividend?", "expected_doc": "Dividend", "expected_keywords": ["dividend", "pat", "cet1"]},
    {"question": "What is the maximum eligible dividend calculation?", "expected_doc": "Dividend", "expected_keywords": ["dividend", "percentage", "profit"]},
    {"question": "What supervisory returns must banks submit?", "expected_doc": "Supervisory Returns", "expected_keywords": ["returns", "supervisory", "bank"]},
    {"question": "How is vigilance defined in bank management?", "expected_doc": "Miscellaneous", "expected_keywords": ["vigilance", "management", "corruption"]},
]

def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save the golden set as an artifact on first run
    if not EVAL_FILE.exists():
        with EVAL_FILE.open("w", encoding="utf-8") as f:
            for q in EVAL_QUESTIONS:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"✅ Golden eval set saved to {EVAL_FILE}")

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    emb_config = config.get("embedding", {})

    print("Loading embedding model & vector DB...")
    embed_model = SentenceTransformer(emb_config.get("model_name", "BAAI/bge-small-en-v1.5"))
    client = chromadb.PersistentClient(path=str(BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")))
    collection = client.get_collection(name=emb_config.get("collection_name", "rbi_rag_chunks"))

    results = []
    hits = 0

    print(f"\nEvaluating {len(EVAL_QUESTIONS)} questions...\n")

    for i, q in enumerate(EVAL_QUESTIONS, 1):
        start = time.time()

        # Format query for BGE embedding model
        if "bge" in emb_config.get("model_name", "").lower():
            emb = embed_model.encode([f"Represent this sentence for searching relevant passages: {q['question']}"])[0].tolist()
        else:
            emb = embed_model.encode([q['question']])[0].tolist()

        # Retrieve top 3 chunks
        res = collection.query(query_embeddings=[emb], n_results=3, include=["documents", "metadatas"])
        latency_ms = int((time.time() - start) * 1000)

        titles = [m.get("title", "") for m in res["metadatas"][0]]
        all_text = "\n".join(res["documents"][0]).lower()

        # Metric 1: Did the correct document appear in top-3?
        hit = any(q["expected_doc"].lower() in t.lower() for t in titles)
        if hit:
            hits += 1

        # Metric 2: Do the chunks contain the key facts?
        found = [k for k in q["expected_keywords"] if k.lower() in all_text]
        recall = round(len(found) / len(q["expected_keywords"]), 2)

        status = "✅" if hit else "❌"
        print(f"{status} [{i:02d}] {q['question'][:55]}... | Hit: {hit} | Recall: {recall} | {latency_ms}ms")

        results.append({
            "question": q["question"],
            "expected_doc": q["expected_doc"],
            "retrieval_hit": hit,
            "keyword_recall": recall,
            "keywords_found": found,
            "top_titles": titles,
            "latency_ms": latency_ms,
        })

    # ------------------------------
    # Summary Metrics
    # ------------------------------
    hit_rate = round(hits / len(EVAL_QUESTIONS) * 100, 1)
    avg_recall = round(sum(r["keyword_recall"] for r in results) / len(results) * 100, 1)
    avg_latency = round(sum(r["latency_ms"] for r in results) / len(results))

    report = {
        "created_at": datetime.now().isoformat(),
        "total_questions": len(EVAL_QUESTIONS),
        "retrieval_hit_at_3_pct": hit_rate,
        "avg_context_recall_pct": avg_recall,
        "avg_retrieval_latency_ms": avg_latency,
        "results": results,
    }

    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print("📊 EVALUATION RESULTS (METHOD 1: CUSTOM GOLDEN SET)")
    print("=" * 60)
    print(f"Retrieval Hit@3:      {hit_rate}%   (target ≥ 80%)")
    print(f"Avg Context Recall:   {avg_recall}%   (target ≥ 70%)")
    print(f"Avg Retrieval Latency: {avg_latency}ms")
    print(f"Report saved to: {REPORT_FILE}")

if __name__ == "__main__":
    main()