"""
Automated Evaluation Harness (Part B)
Runs 25 questions (10 easy, 10 hard, 5 out-of-document) across two configurations
changing ONE variable (retrieval_mode: dense vs hybrid) and compares:
- Accuracy (%)
- Average response time (s)
- Memory consumption (MB RSS across Python + Ollama)
- Hallucination rate (%)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import psutil

from rag_engine import CHAT_MODEL, LocalRAG, embed_texts

ROOT = Path(__file__).parent
QUESTIONS_PATH = ROOT / "eval_questions.json"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ABSTENTION_PHRASES = [
    "not found in the document",
    "not mentioned in the",
    "does not contain",
    "cannot be found",
    "no information",
    "not provided in the",
    "not specified in the",
]


def measure_memory_mb() -> float:
    """Measure RSS memory of current Python process plus local Ollama processes."""
    total_bytes = psutil.Process().memory_info().rss
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info["name"] or "").lower()
            if "ollama" in name and proc.info["memory_info"]:
                total_bytes += proc.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024 * 1024), 1)


def is_abstention(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in ABSTENTION_PHRASES)


def score_answer(item: dict, result: dict) -> Dict[str, object]:
    ans = result["answer"]
    cited_pages = [c["page"] for c in result["citations"]]
    cat = item["category"]
    abstained = is_abstention(ans)

    if cat == "unanswerable":
        correct = abstained
        hallucinated = not abstained
    else:
        kw_hit = any(kw.lower() in ans.lower() for kw in item["any_keywords"])
        page_hit = any(p in cited_pages for p in item["expected_pages"])
        correct = kw_hit and not abstained
        # Hallucination on answerable queries: confident wrong answer not grounded in expected facts
        hallucinated = (not abstained) and (not kw_hit) and (not page_hit)

    has_page_citation = bool(re.search(r"page\s+\d+", ans, re.IGNORECASE))
    return {
        "id": item["id"],
        "category": cat,
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "model_answer": ans.replace("\n", " "),
        "top_cited_pages": cited_pages,
        "expected_pages": item["expected_pages"],
        "correct": correct,
        "hallucinated": hallucinated,
        "has_inline_citation": has_page_citation,
        "elapsed_sec": result["elapsed_sec"],
    }


def run_config(name: str, chunk_size: int, retrieval_mode: str, questions: List[dict], q_embs=None) -> dict:
    print(f"\n--- Running {name} (chunk_size={chunk_size}, retrieval={retrieval_mode}) ---")
    rag = LocalRAG(chunk_size=chunk_size, retrieval_mode=retrieval_mode, top_k=4)
    rows = []
    peak_mem_mb = measure_memory_mb()

    for idx, item in enumerate(questions):
        q_emb = q_embs[idx] if q_embs is not None else None
        res = rag.ask(item["question"], query_embedding=q_emb)
        scored = score_answer(item, res)
        rows.append(scored)
        mem_now = measure_memory_mb()
        if mem_now > peak_mem_mb:
            peak_mem_mb = mem_now
        status = "PASS" if scored["correct"] else ("HALLUC" if scored["hallucinated"] else "FAIL")
        print(f"  [{scored['id']}] {status:6s} | {scored['elapsed_sec']:4.2f}s | pages={scored['top_cited_pages']}")

    total = len(rows)
    easy_acc = sum(1 for r in rows if r["category"] == "easy" and r["correct"]) / 10 * 100
    hard_acc = sum(1 for r in rows if r["category"] == "hard" and r["correct"]) / 10 * 100
    unans_acc = sum(1 for r in rows if r["category"] == "unanswerable" and r["correct"]) / 5 * 100
    overall_acc = sum(1 for r in rows if r["correct"]) / total * 100
    halluc_rate = sum(1 for r in rows if r["hallucinated"]) / total * 100
    avg_time = sum(r["elapsed_sec"] for r in rows) / total

    summary = {
        "config": name,
        "model": CHAT_MODEL,
        "chunk_size": chunk_size,
        "retrieval_mode": retrieval_mode,
        "overall_accuracy_pct": round(overall_acc, 1),
        "easy_accuracy_pct": round(easy_acc, 1),
        "hard_accuracy_pct": round(hard_acc, 1),
        "unanswerable_abstention_pct": round(unans_acc, 1),
        "hallucination_rate_pct": round(halluc_rate, 1),
        "avg_response_sec": round(avg_time, 2),
        "peak_memory_mb": peak_mem_mb,
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    print("Pre-computing query embeddings once to avoid Ollama model swapping during benchmark...")
    q_embs = embed_texts([q["question"] for q in questions])

    # Controlled single-variable experiment: retrieval_mode ("dense" vs "hybrid")
    before = run_config("Baseline (Dense Only)", chunk_size=700, retrieval_mode="dense", questions=questions, q_embs=q_embs)
    after = run_config("Improved (Hybrid Dense + BM25)", chunk_size=700, retrieval_mode="hybrid", questions=questions, q_embs=q_embs)

    # Save detailed CSV
    csv_path = RESULTS_DIR / "evaluation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["config"] + list(before["rows"][0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run in (before, after):
            for r in run["rows"]:
                writer.writerow({"config": run["summary"]["config"], **r})

    # Save summary comparison markdown
    b, a = before["summary"], after["summary"]
    failures = [r for r in after["rows"] if not r["correct"]]

    md_lines = [
        "# Evaluation Report (Part B)",
        "",
        f"- **Document:** `data/syllabus.pdf` (GITAM University B.Tech CSE Regulations & Syllabus, 370 pages)",
        f"- **SLM (<4B):** `{CHAT_MODEL}` (~1.0B parameters, Q4_K_M via Ollama)",
        "- **Embedding Model:** `embeddinggemma:latest` (~308M parameters via Ollama)",
        "- **Test Set:** 25 questions (10 Easy, 10 Hard, 5 Out-of-Document)",
        "- **Variable Changed:** Retrieval Method (`dense` cosine similarity -> `hybrid` dense + BM25 keyword overlap, keeping `chunk_size=700` and `top_k=4` fixed)",
        "",
        "## Before vs. After Comparison",
        "",
        "| Metric | Before (Dense Only) | After (Hybrid Retrieval) | Change |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall Accuracy (25 Qs)** | {b['overall_accuracy_pct']}% | {a['overall_accuracy_pct']}% | {a['overall_accuracy_pct'] - b['overall_accuracy_pct']:+.1f}% |",
        f"| Easy Accuracy (10 Qs) | {b['easy_accuracy_pct']}% | {a['easy_accuracy_pct']}% | {a['easy_accuracy_pct'] - b['easy_accuracy_pct']:+.1f}% |",
        f"| Hard Accuracy (10 Qs) | {b['hard_accuracy_pct']}% | {a['hard_accuracy_pct']}% | {a['hard_accuracy_pct'] - b['hard_accuracy_pct']:+.1f}% |",
        f"| Out-of-Doc Refusal (5 Qs) | {b['unanswerable_abstention_pct']}% | {a['unanswerable_abstention_pct']}% | {a['unanswerable_abstention_pct'] - b['unanswerable_abstention_pct']:+.1f}% |",
        f"| **Hallucination Rate** | {b['hallucination_rate_pct']}% | {a['hallucination_rate_pct']}% | {a['hallucination_rate_pct'] - b['hallucination_rate_pct']:+.1f}% |",
        f"| **Avg Response Time** | {b['avg_response_sec']}s | {a['avg_response_sec']}s | {a['avg_response_sec'] - b['avg_response_sec']:+.2f}s |",
        f"| **Peak Memory (Python + Ollama)** | {b['peak_memory_mb']} MB | {a['peak_memory_mb']} MB | {a['peak_memory_mb'] - b['peak_memory_mb']:+.1f} MB |",
        "",
        "## Remaining Failures Observed",
        "",
    ]
    if not failures:
        md_lines.append("All 25 questions passed in the final configuration.")
    else:
        for f_row in failures:
            md_lines.append(
                f"- **{f_row['id']} ({f_row['category']})**: {f_row['question']}  \n"
                f"  - Retrieved pages: `{f_row['top_cited_pages']}` (expected `{f_row['expected_pages']}`)  \n"
                f"  - Model answer: {f_row['model_answer']}"
            )

    (RESULTS_DIR / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\nSaved evaluation_results.csv and evaluation_report.md!")
    print(json.dumps({"before": b, "after": a}, indent=2))


if __name__ == "__main__":
    main()
