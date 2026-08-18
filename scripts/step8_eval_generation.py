import json
import yaml
import chromadb
import time
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "configs" / "pipeline.yaml"
REPORT_FILE = BASE_DIR / "data" / "reports" / "step8_llm_judge_report.json"

# 5 Complex questions to test generation quality
EVAL_QUESTIONS = [
    "What are the rules for cryptographic controls in AIFIs?",
    "What are the eligibility norms for statutory auditors?",
    "What security controls apply to internet banking?",
    "How is vigilance defined in bank management?",
    "What is the maximum eligible dividend calculation?"
]

def main():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    emb_config = config.get("embedding", {})
    llm_config = config.get("llm", {})

    print("🧠 Loading models for LLM-as-a-Judge Evaluation...")
    embed_model = SentenceTransformer(emb_config.get("model_name", "BAAI/bge-small-en-v1.5"))
    client = chromadb.PersistentClient(path=str(BASE_DIR / emb_config.get("vector_db_path", "data/vectorstore/chroma")))
    collection = client.get_collection(name=emb_config.get("collection_name", "rbi_rag_chunks"))

    llm_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )
    llm_model = llm_config.get("model_name", "nvidia/llama-3.1-nemotron-70b-instruct:free") 

    results = []
    print(f"\nRunning LLM-as-a-Judge on {len(EVAL_QUESTIONS)} questions...\n")
    
    for i, question in enumerate(EVAL_QUESTIONS, 1):
        # 1. Retrieve Context (Same as Step 7)
        if "bge" in emb_config.get("model_name", "").lower():
            emb = embed_model.encode([f"Represent this sentence for searching relevant passages: {question}"])[0].tolist()
        else:
            emb = embed_model.encode([question])[0].tolist()
            
        res = collection.query(query_embeddings=[emb], n_results=3, include=["documents", "metadatas"])
        context_str = "\n\n".join(res["documents"][0])
        
        # 2. Generate Answer (The RAG Pipeline)
        system_prompt = """You are an expert RBI regulatory compliance assistant. 
        Answer the user's question using ONLY the provided context.
        Format your answer cleanly using Markdown."""
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"
        
        answer_response = llm_client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        answer = answer_response.choices[0].message.content
        
        # 3. The Judge Prompt (Evaluating the Answer)
        judge_prompt = f"""You are an expert AI evaluator. Score the following RAG system's answer based on two metrics:
1. Faithfulness (1-5): Is every claim in the answer strictly supported by the provided context? (5 = fully supported, 1 = completely hallucinated)
2. Relevancy (1-5): Does the answer directly and comprehensively address the user's question? (5 = perfectly answers, 1 = off-topic)

User Question: {question}
Retrieved Context: {context_str[:2000]}...
Generated Answer: {answer}

Output ONLY valid JSON in this exact format:
{{"faithfulness": <score>, "relevancy": <score>, "reasoning": "<brief 1 sentence explanation>"}}
"""
        
        judge_response = llm_client.chat.completions.create(
            model=llm_model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0, # Zero temp for strict grading
        )
        
        judge_text = judge_response.choices[0].message.content
        
        # Parse JSON from response (handle markdown code blocks if LLM adds them)
        json_match = re.search(r'\{.*\}', judge_text, re.DOTALL)
        scores = {"faithfulness": 0, "relevancy": 0, "reasoning": "Failed to parse"}
        if json_match:
            try:
                scores = json.loads(json_match.group(0))
            except Exception:
                pass
                
        print(f"[{i}/{len(EVAL_QUESTIONS)}] Q: {question[:50]}...")
        print(f"    🛡️ Faithfulness: {scores.get('faithfulness')}/5 | 🎯 Relevancy: {scores.get('relevancy')}/5")
        print(f"    📝 Reasoning: {scores.get('reasoning')}")
        print("-" * 70)
        
        results.append({
            "question": question,
            "answer": answer,
            "scores": scores
        })
        time.sleep(1.5) # Small delay to respect OpenRouter free-tier rate limits

    # Calculate Averages
    avg_faith = sum(r["scores"].get("faithfulness", 0) for r in results) / len(results)
    avg_rel = sum(r["scores"].get("relevancy", 0) for r in results) / len(results)
    
    report = {
        "method": "LLM-as-a-Judge",
        "total_questions": len(EVAL_QUESTIONS),
        "avg_faithfulness": round(avg_faith, 2),
        "avg_relevancy": round(avg_rel, 2),
        "results": results
    }
    
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    
    print("\n" + "=" * 70)
    print("📊 EVALUATION RESULTS (METHOD 2: LLM-AS-A-JUDGE)")
    print("=" * 70)
    print(f"🛡️  Average Faithfulness: {round(avg_faith, 2)} / 5.0  (Target ≥ 4.5)")
    print(f"🎯 Average Relevancy:   {round(avg_rel, 2)} / 5.0  (Target ≥ 4.0)")
    print(f"📄 Report saved to: {REPORT_FILE}")

if __name__ == "__main__":
    main()