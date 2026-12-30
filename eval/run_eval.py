"""Phase 6: Evaluation script comparing Keyword Baseline vs Local/Colab LLM across 5 languages.

Reports per language:
- Accuracy of each JSON field: operation, target, reference_type, reference_name, district, state, distance_km
- Fully correct parses (all core fields exact match)
- Clarification metrics: correct, missed, unnecessary
- Results WITH and WITHOUT clarification follow-up
- Average response time (s) and peak Python memory use (KB) + Ollama model VRAM (if available)

Examples:
    python -m eval.run_eval --csv data/eval_dev.csv --split dev --mode baseline
    python -m eval.run_eval --csv data/eval_dev.csv --split dev --mode both
    python -m eval.run_eval --csv data/eval_dataset.csv --split test --mode both
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baseline import parse_with_baseline
from src.parser import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_MODEL, LLMParser, apply_clarification_answer
from src.schema import ParsedQuery

EVAL_FIELDS = ("operation", "target", "reference_type", "reference_name", "district", "state", "distance_km")
CORE_EXACT_FIELDS = ("operation", "target", "reference_type", "reference_name", "distance_km")


def _norm(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    return s or None


def _compare_fields(expected: dict[str, Any], predicted: ParsedQuery | None) -> dict[str, bool]:
    if predicted is None:
        return {f: False for f in EVAL_FIELDS}
    pred = predicted.model_dump()
    return {f: _norm(expected.get(f)) == _norm(pred.get(f)) for f in EVAL_FIELDS}


def _ollama_vram_mb(base_url: str) -> float | None:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/ps", timeout=5)
        r.raise_for_status()
        models = r.json().get("models", [])
        if models:
            return round(models[0].get("size_vram", 0) / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def _evaluate_system(
    rows: list[dict[str, str]],
    system_name: str,
    llm_parser: LLMParser | None = None,
    apply_rules: bool = True,
) -> dict[str, Any]:
    tracemalloc.start()
    per_lang: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "valid_json": 0,
            "field_ok": {f: 0 for f in EVAL_FIELDS},
            "full_exact": 0,
            "full_exact_after_clar": 0,
            "clar_correct": 0,
            "clar_missed": 0,
            "clar_unnecessary": 0,
            "time_sum": 0.0,
        }
    )
    details: list[dict[str, Any]] = []

    for row in rows:
        lang = row["language"]
        question = row["question"]
        expected = json.loads(row["expected_json"])
        exp_clar = row["needs_clarification"].strip().lower() == "true"
        exp_ans = row.get("expected_answer_to_clarification", "").strip()

        stats = per_lang[lang]
        stats["total"] += 1

        t0 = time.perf_counter()
        attempts = 1
        error = None
        if system_name == "baseline":
            pred = parse_with_baseline(question)
            elapsed = time.perf_counter() - t0
            valid = True
        else:
            assert llm_parser is not None
            res = llm_parser.parse(question, apply_rules=apply_rules)
            elapsed = res.elapsed_s
            attempts = res.attempts
            valid = res.ok and res.parsed is not None
            pred = res.parsed
            error = res.error

        stats["time_sum"] += elapsed
        if valid:
            stats["valid_json"] += 1

        field_matches = _compare_fields(expected, pred)
        for f, ok in field_matches.items():
            stats["field_ok"][f] += int(ok)

        exact_before = all(field_matches[f] for f in CORE_EXACT_FIELDS)
        stats["full_exact"] += int(exact_before)

        # Clarification metrics
        pred_clar = bool(pred.needs_clarification) if pred is not None else False
        if exp_clar and pred_clar:
            stats["clar_correct"] += 1
        elif exp_clar and not pred_clar:
            stats["clar_missed"] += 1
        elif not exp_clar and pred_clar:
            stats["clar_unnecessary"] += 1

        # Simulate user answering the clarification question
        pred_after = pred
        if pred is not None and pred_clar and exp_ans:
            pred_after = apply_clarification_answer(pred, exp_ans)
        expected_after = dict(expected)
        if exp_clar and exp_ans:
            merged_exp = apply_clarification_answer(ParsedQuery(**expected), exp_ans)
            expected_after = merged_exp.model_dump()
        matches_after = _compare_fields(expected_after, pred_after)
        exact_after = all(matches_after[f] for f in CORE_EXACT_FIELDS)
        stats["full_exact_after_clar"] += int(exact_after)

        details.append(
            {
                "id": row["id"],
                "language": lang,
                "system": system_name,
                "question": question,
                "valid_json": valid,
                "attempts": attempts,
                "elapsed_s": round(elapsed, 3),
                "exp_clar": exp_clar,
                "pred_clar": pred_clar,
                "exact_before_clar": exact_before,
                "exact_after_clar": exact_after,
                "error": error,
                **{f"{f}_ok": field_matches[f] for f in EVAL_FIELDS},
            }
        )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    summary: dict[str, Any] = {}
    for lang, s in per_lang.items():
        n = s["total"]
        summary[lang] = {
            "n": n,
            "valid_json_pct": round(100 * s["valid_json"] / n, 1),
            "field_acc_pct": {f: round(100 * s["field_ok"][f] / n, 1) for f in EVAL_FIELDS},
            "full_exact_pct": round(100 * s["full_exact"] / n, 1),
            "full_exact_after_clar_pct": round(100 * s["full_exact_after_clar"] / n, 1),
            "clar_correct": s["clar_correct"],
            "clar_missed": s["clar_missed"],
            "clar_unnecessary": s["clar_unnecessary"],
            "avg_time_s": round(s["time_sum"] / n, 3),
        }

    return {
        "system": system_name,
        "peak_python_mem_kb": round(peak_bytes / 1024, 1),
        "ollama_vram_mb": _ollama_vram_mb(llm_parser.base_url) if llm_parser is not None else None,
        "by_language": summary,
        "details": details,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n=== Evaluation: {report['system']} ===")
    print(f"Peak Python memory: {report['peak_python_mem_kb']} KB | Ollama VRAM: {report['ollama_vram_mb']} MB")
    header = (
        f"{'Language':10s} | {'N':>2s} | {'JSON%':>5s} | {'Op%':>5s} | {'Tgt%':>5s} | "
        f"{'RefT%':>5s} | {'RefN%':>5s} | {'Dist%':>5s} | {'Exact%':>6s} | {'AfterC%':>7s} | "
        f"{'C/M/U':>7s} | {'AvgS':>5s}"
    )
    print(header)
    print("-" * len(header))
    for lang, s in report["by_language"].items():
        fa = s["field_acc_pct"]
        cmu = f"{s['clar_correct']}/{s['clar_missed']}/{s['clar_unnecessary']}"
        print(
            f"{lang:10s} | {s['n']:>2d} | {s['valid_json_pct']:>5.1f} | {fa['operation']:>5.1f} | "
            f"{fa['target']:>5.1f} | {fa['reference_type']:>5.1f} | {fa['reference_name']:>5.1f} | "
            f"{fa['distance_km']:>5.1f} | {s['full_exact_pct']:>6.1f} | {s['full_exact_after_clar_pct']:>7.1f} | "
            f"{cmu:>7s} | {s['avg_time_s']:>5.2f}"
        )
    print("(C/M/U = Clarification Correct / Missed / Unnecessary)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate baseline and LLM parsers across 5 languages.")
    ap.add_argument("--csv", default="data/eval_dev.csv", help="Path to evaluation CSV file.")
    ap.add_argument("--split", choices=["dev", "test"], default="dev", help="Which split to evaluate.")
    ap.add_argument("--mode", choices=["baseline", "llm", "both"], default="baseline", help="Which system(s) to run.")
    ap.add_argument("--base-url", default=DEFAULT_OLLAMA_BASE_URL, help="Ollama server URL.")
    ap.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    ap.add_argument("--no-rules", action="store_true", help="Disable deterministic clarification safety rules.")
    ap.add_argument("--out", default="eval/results_latest.json", help="Path to save JSON summary.")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split", "").strip().lower() == args.split]

    if not rows:
        print(f"No rows found for split='{args.split}' in {csv_path}")
        return

    print(f"Loaded {len(rows)} '{args.split}' questions from {csv_path}")
    all_reports: dict[str, Any] = {}

    if args.mode in ("baseline", "both"):
        rep_base = _evaluate_system(rows, "baseline")
        _print_report(rep_base)
        all_reports["baseline"] = rep_base

    if args.mode in ("llm", "both"):
        parser = LLMParser(base_url=args.base_url, model=args.model)
        label = f"{args.model}_rules={'off' if args.no_rules else 'on'}"
        rep_llm = _evaluate_system(rows, label, llm_parser=parser, apply_rules=not args.no_rules)
        _print_report(rep_llm)
        all_reports[label] = rep_llm

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to {out_path}")


if __name__ == "__main__":
    main()
