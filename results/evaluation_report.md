# Evaluation Report (Part B)

- **Document:** `data/syllabus.pdf` (GITAM University B.Tech CSE Regulations & Syllabus, 370 pages, 1,280 chunks)
- **SLM (<4B):** `gemma3:1b` (~1.0B parameters, Q4_K_M via Ollama)
- **Embedding Model:** `embeddinggemma:latest` (~308M parameters via Ollama)
- **Test Set:** 25 questions (10 Easy, 10 Hard, 5 Out-of-Document)
- **Variable Changed:** Retrieval Method (`dense` cosine similarity -> `hybrid` dense + BM25 keyword overlap, keeping `chunk_size=700` and `top_k=4` fixed)

## Before vs. After Comparison

| Metric | Before (Dense Only) | After (Hybrid Retrieval) | Change |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy (25 Qs)** | 60.0% | **72.0%** | **+12.0%** |
| Easy Accuracy (10 Qs) | 50.0% | **70.0%** | +20.0% |
| Hard Accuracy (10 Qs) | 60.0% | **60.0%** | +0.0% |
| Out-of-Doc Refusal (5 Qs) | 80.0% | **100.0%** | **+20.0%** |
| **Hallucination Rate** | 4.0% | **4.0%** | +0.0% |
| **Avg Response Time** | 0.65s | **0.53s** | **-0.12s** |
| **Python Process RSS** | 177.5 MB | **176.7 MB** | -0.8 MB |
| **Ollama Model Memory (`ollama ps`)** | ~1,568 MB (`gemma3:1b` 875 MB + `embeddinggemma` 693 MB) | **~1,568 MB** | — |
| **Total On-Device Footprint** | ~1.75 GB | **~1.74 GB** | — |

---

## 3 Worst Failures & Planned Fixes

### 1. `E2` — Wrong Total Credit Answer (`21` instead of `165`)
* **Question:** *"What is the total credit requirement for the GITAM BTech CSE program?"*
* **Observed Output:** `"The total credits for the 2019-20 admit batch will be 21 credits."` (Incorrect — the actual total is **165 credits** on Page 21).
* **Root Cause:** Page 21's `"Category and Credits"` summary table did not enter the top-4 retrieved chunks (`[5, 17, 4, 6]`), so the 1B model latched onto a single-semester credit total on Page 17 instead.
* **Planned Fix:** Increase `top_k` from `4` to `6` and inject section-header metadata (`[Section: Category and Credits]`) into each chunk so summary tables rank first on aggregate queries.

### 2. `H7` — False Abstention on Multi-Column Credit Comparison Table
* **Question:** *"How many Program Core (PC) credits and Program Elective (PE) credits are in GITAM BTech CSE compared to AICTE?"*
* **Observed Output:** `"Not found in the document."` (False negative — Page 21 was retrieved, containing `55` PC vs `48` AICTE and `18` PE vs `18` AICTE).
* **Root Cause:** The table headers (`GITAM | Credits suggested by AICTE`) and row values are separated across lines, causing the 1B model to abstain rather than guess column ownership.
* **Planned Fix:** Convert detected PDF tables into Markdown tables (`| Category | GITAM | AICTE |`) during ingestion using `pymupdf.find_tables()`.

### 3. `E6` — False Abstention on Footnoted Table Threshold (`>8.0*`)
* **Question:** *"What is the CGPA required for First Class with Distinction after completing the program?"*
* **Observed Output:** `"Not found in the document."` (False negative — Page 13 was retrieved twice in top-4).
* **Root Cause:** In Table 3 on Page 13, the value `>8.0*` includes an asterisk pointing to a footnote below the table, which confused the 1B model under the strict grounding prompt.
* **Planned Fix:** Upgrade the SLM to a 3B model (`qwen2.5:3b` or `llama3.2:3b`, still strictly <4B) for stronger table/footnote comprehension.

---

## Detailed Per-Question CSV
Full per-question outputs, latencies, and retrieved page lists are saved in [`results/evaluation_results.csv`](evaluation_results.csv).
