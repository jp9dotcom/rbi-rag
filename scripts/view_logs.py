import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "data" / "logs" / "llm_calls.jsonl"


def main():
    if not LOG_FILE.exists():
        print("📊 No logs found yet. Make some API calls first!")
        return

    print("\n" + "=" * 80)
    print("📊 RBI RAG API USAGE & PERFORMANCE LOGS")
    print("=" * 80)

    with open(LOG_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    total_calls = len(lines)

    print(f"Showing last {min(10, total_calls)} calls:\n")

    for line in lines[-10:]:
        try:
            data = json.loads(line)
            status_icon = "✅" if data.get("status") == "success" else "❌"

            print(f"{status_icon} 🕒 {data['timestamp']}")
            print(f"   Query: {data['query'][:60]}...")
            print(f"   Tokens: {data['input_tokens']} in / {data['output_tokens']} out (Total: {data['total_tokens']})")
            print(f"   Duration: {data['duration_ms']}ms | Model: {data['model_used']}")
            print("-" * 60)
        except Exception:
            continue

    # Recalculate total tokens across ALL logs
    total_tokens_all = 0
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                total_tokens_all += json.loads(line).get("total_tokens", 0)
            except Exception:
                continue

    print(f"\n📈 TOTAL CALLS LOGGED: {total_calls}")
    print(f"💰 TOTAL TOKENS USED: {total_tokens_all}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()