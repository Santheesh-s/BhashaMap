"""Phase 2 Feasibility Check: Test a local/Colab Ollama model on 20 multilingual questions.

Tests 4 questions each in English, Tamil, Tanglish, Hindi, and Hinglish.
Run from project root AFTER setting OLLAMA_BASE_URL and OLLAMA_MODEL in .env:
    python -m src.feasibility_llm
"""

import json
import os
import time
from pathlib import Path
from typing import Literal, Optional

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OUTPUT_DIR = Path("eval")


class ParsedQuery(BaseModel):
    operation: Literal["nearby", "inside", "count", "nearest"]
    target: Literal["hospital", "clinic", "school", "college", "pharmacy", "ATM"]
    reference_type: Literal["place", "river", "area"]
    reference_name: str
    district: Optional[str] = None
    state: Optional[str] = None
    distance_km: Optional[float] = None
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


SYSTEM_PROMPT = """You convert a user's question about places in India into a single JSON object.
Respond with JSON ONLY — no markdown fences, no extra explanation.

Allowed values:
- operation: "nearby", "inside", "count", or "nearest"
- target: "hospital", "clinic", "school", "college", "pharmacy", or "ATM"
- reference_type: "place", "river", or "area"
- reference_name: short English name of the place, river, or area (string)
- district: district name if mentioned, else null
- state: state name if mentioned, else null
- distance_km: number in kilometers if mentioned, else null
- needs_clarification: true if the distance is missing for a "nearby" question or the place is unclear, else false
- clarification_question: if needs_clarification is true, write a short question in the SAME language/style as the user; else null

Output schema:
{"operation": "...", "target": "...", "reference_type": "place|river|area", "reference_name": "...", "district": null, "state": null, "distance_km": null, "needs_clarification": false, "clarification_question": null}"""

# 20 quick feasibility questions (4 per language)
TEST_QUESTIONS = [
    # English
    {"id": "en1", "lang": "English", "q": "Show hospitals inside Erode district", "op": "inside", "target": "hospital", "ref_type": "area", "clar": False},
    {"id": "en2", "lang": "English", "q": "Find pharmacies within 2 km of Madurai railway station", "op": "nearby", "target": "pharmacy", "ref_type": "place", "clar": False},
    {"id": "en3", "lang": "English", "q": "How many colleges are in Coimbatore?", "op": "count", "target": "college", "ref_type": "area", "clar": False},
    {"id": "en4", "lang": "English", "q": "Hospitals near the Kaveri river", "op": "nearby", "target": "hospital", "ref_type": "river", "clar": True},
    # Tamil
    {"id": "ta1", "lang": "Tamil", "q": "ஈரோடு மாவட்டத்தில் உள்ள மருத்துவமனைகளைக் காட்டு", "op": "inside", "target": "hospital", "ref_type": "area", "clar": False},
    {"id": "ta2", "lang": "Tamil", "q": "சேலம் அருகில் 3 கிமீ தொலைவில் உள்ள மருந்தகங்கள் எவை?", "op": "nearby", "target": "pharmacy", "ref_type": "place", "clar": False},
    {"id": "ta3", "lang": "Tamil", "q": "மதுரையில் எத்தனை பள்ளிகள் உள்ளன?", "op": "count", "target": "school", "ref_type": "area", "clar": False},
    {"id": "ta4", "lang": "Tamil", "q": "காவிரி ஆற்றின் அருகில் உள்ள மருத்துவமனைகள்", "op": "nearby", "target": "hospital", "ref_type": "river", "clar": True},
    # Tanglish
    {"id": "tg1", "lang": "Tanglish", "q": "Erode la irukura hospitals kaatu", "op": "inside", "target": "hospital", "ref_type": "area", "clar": False},
    {"id": "tg2", "lang": "Tanglish", "q": "Coimbatore bus stand kitta 2 km la ATM enga iruku?", "op": "nearby", "target": "ATM", "ref_type": "place", "clar": False},
    {"id": "tg3", "lang": "Tanglish", "q": "Trichy la evlo colleges iruku?", "op": "count", "target": "college", "ref_type": "area", "clar": False},
    {"id": "tg4", "lang": "Tanglish", "q": "Erode la river pakkathula irukura hospitals kaatu", "op": "nearby", "target": "hospital", "ref_type": "river", "clar": True},
    # Hindi
    {"id": "hi1", "lang": "Hindi", "q": "जयपुर जिले में अस्पताल दिखाओ", "op": "inside", "target": "hospital", "ref_type": "area", "clar": False},
    {"id": "hi2", "lang": "Hindi", "q": "पुणे रेलवे स्टेशन के पास 2 किमी में फार्मेसी कहाँ है?", "op": "nearby", "target": "pharmacy", "ref_type": "place", "clar": False},
    {"id": "hi3", "lang": "Hindi", "q": "भोपाल में कितने स्कूल हैं?", "op": "count", "target": "school", "ref_type": "area", "clar": False},
    {"id": "hi4", "lang": "Hindi", "q": "लखनऊ में सबसे नजदीकी एटीएम कौन सा है?", "op": "nearest", "target": "ATM", "ref_type": "place", "clar": False},
    # Hinglish
    {"id": "hg1", "lang": "Hinglish", "q": "Indore mein kitne clinics hain?", "op": "count", "target": "clinic", "ref_type": "area", "clar": False},
    {"id": "hg2", "lang": "Hinglish", "q": "Nagpur ke paas 5 km mein hospitals dikhao", "op": "nearby", "target": "hospital", "ref_type": "place", "clar": False},
    {"id": "hg3", "lang": "Hinglish", "q": "Ganga river ke paas schools dikhao", "op": "nearby", "target": "school", "ref_type": "river", "clar": True},
    {"id": "hg4", "lang": "Hinglish", "q": "Mysore palace ke sabse close ATM kaunsa hai?", "op": "nearest", "target": "ATM", "ref_type": "place", "clar": False},
]


def call_ollama(question: str) -> tuple[str, float]:
    """Call Ollama /api/chat and return (raw_content, elapsed_seconds)."""
    payload = {
        "model": OLLAMA_MODEL,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json()["message"]["content"], elapsed


def main() -> None:
    print("=== Phase 2: LLM Feasibility Check (20 questions) ===")
    print(f"Server: {OLLAMA_BASE_URL}")
    print(f"Model : {OLLAMA_MODEL}")

    # Quick health check
    try:
        ping = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        ping.raise_for_status()
        models = [m["name"] for m in ping.json().get("models", [])]
        print(f"Available models on server: {models}")
    except Exception as exc:
        print(f"\nERROR: Cannot reach Ollama at {OLLAMA_BASE_URL}")
        print(f"Reason: {exc}")
        print("Start docs/colab_ollama.ipynb in Google Colab and paste the tunnel URL into .env first.")
        return

    results = []
    by_lang: dict[str, dict[str, int]] = {}

    for item in TEST_QUESTIONS:
        lang = item["lang"]
        stats = by_lang.setdefault(lang, {"total": 0, "valid_json": 0, "op_ok": 0, "target_ok": 0, "ref_ok": 0, "clar_ok": 0, "all_ok": 0})
        stats["total"] += 1

        row = {"id": item["id"], "lang": lang, "question": item["q"]}
        try:
            raw, elapsed = call_ollama(item["q"])
            row["elapsed_s"] = round(elapsed, 2)
            row["raw"] = raw
            parsed = ParsedQuery.model_validate_json(raw)
            row["parsed"] = parsed.model_dump()
            stats["valid_json"] += 1

            op_ok = parsed.operation == item["op"]
            target_ok = parsed.target == item["target"]
            ref_ok = parsed.reference_type == item["ref_type"]
            clar_ok = parsed.needs_clarification == item["clar"]
            all_ok = op_ok and target_ok and ref_ok and clar_ok

            stats["op_ok"] += int(op_ok)
            stats["target_ok"] += int(target_ok)
            stats["ref_ok"] += int(ref_ok)
            stats["clar_ok"] += int(clar_ok)
            stats["all_ok"] += int(all_ok)

            status = "PASS" if all_ok else f"PARTIAL (op={op_ok}, tgt={target_ok}, ref={ref_ok}, clar={clar_ok})"
            print(f"[{item['id']}] {lang:8s} | {elapsed:5.2f}s | {status} | {item['q']}")
        except (ValidationError, json.JSONDecodeError) as exc:
            row["error"] = f"Invalid JSON: {exc}"
            print(f"[{item['id']}] {lang:8s} | INVALID JSON | {item['q']}")
        except Exception as exc:
            row["error"] = str(exc)
            print(f"[{item['id']}] {lang:8s} | ERROR: {exc} | {item['q']}")

        results.append(row)

    print("\n=== Summary by Language ===")
    print(f"{'Language':10s} | {'ValidJSON':>9s} | {'Op':>5s} | {'Target':>6s} | {'RefType':>7s} | {'Clar':>5s} | {'All4':>5s}")
    print("-" * 66)
    for lang, s in by_lang.items():
        n = s["total"]
        print(f"{lang:10s} | {s['valid_json']:>7d}/{n} | {s['op_ok']:>3d}/{n} | {s['target_ok']:>4d}/{n} | {s['ref_ok']:>5d}/{n} | {s['clar_ok']:>3d}/{n} | {s['all_ok']:>3d}/{n}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_model = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
    out_file = OUTPUT_DIR / f"feasibility_{safe_model}.json"
    out_file.write_text(json.dumps({"model": OLLAMA_MODEL, "by_lang": by_lang, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_file}")


if __name__ == "__main__":
    main()
