# On-Device Campus AI Assistant — GITAM University (Hyderabad)

A **100% local, zero-cloud, zero-API-cost** question-answering assistant over **GITAM University's 370-page B.Tech CSE Regulations & Syllabus PDF** (`data/syllabus.pdf`, applicable across GITAM campuses including Hyderabad), running an open-source small language model under 4B parameters (`gemma3:1b` via Ollama) with **exact page & passage citations** for every answer.

---

## Quickstart (Runs in Under 5 Minutes)

### 1. Prerequisites
* Python 3.10+
* [Ollama](https://ollama.com/) installed and running locally
* Pull the local SLM (<4B parameters) and optional local embedding model:
  ```powershell
  ollama pull gemma3:1b
  ollama pull embeddinggemma
  ```

### 2. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run the Assistant
* **Option A — Browser Web UI (Best for Demo):**
  ```powershell
  python web_ui.py
  ```
  Open `http://127.0.0.1:8000` in your browser to explore the Welcome Page, animated Quick Search dropdown (21 preset GITAM questions), and clickable page citations.

* **Option B — Interactive CLI:**
  ```powershell
  python app.py
  ```
  Or single-question mode:
  ```powershell
  python app.py --ask "What is the minimum attendance percentage required in a semester to attend end semester examinations at GITAM?"
  ```

* **Option C — Re-run the 25-Question Evaluation Benchmark:**
  ```powershell
  python evaluate.py
  ```

---

## Results Summary (Part B)
Tested on **25 GITAM-specific questions** (10 easy, 10 hard, 5 out-of-document) changing **1 variable** (retrieval method: `dense` -> `hybrid`):

| Metric | Before (Dense Only) | After (Hybrid Dense + BM25) |
| :--- | :---: | :---: |
| **Overall Accuracy (25 Qs)** | 60.0% | **72.0% (+12.0%)** |
| **Easy Accuracy (10 Qs)** | 50.0% | **70.0% (+20.0%)** |
| **Out-of-Doc Safe Refusal (5 Qs)** | 80.0% | **100.0% (+20.0%)** |
| **Avg Response Time** | 0.65s | **0.53s** |
| **Total On-Device Memory** | ~1.75 GB | **~1.74 GB** |

---

## Deliverables Index
* **Codebase:** [`rag_engine.py`](rag_engine.py), [`app.py`](app.py), [`web_ui.py`](web_ui.py), [`evaluate.py`](evaluate.py)
* **Public 40+ Page Document:** [`data/syllabus.pdf`](data/syllabus.pdf) (GITAM B.Tech CSE Regulations & Syllabus, 370 pages)
* **Evaluation Dataset & Results:** [`eval_questions.json`](eval_questions.json), [`results/evaluation_report.md`](results/evaluation_report.md), [`results/evaluation_results.csv`](results/evaluation_results.csv)
* **25 Private Universities Scoring (Part C):** [`data/india_private_universities_ai_score.csv`](data/india_private_universities_ai_score.csv), [`docs/university_scoring_report.md`](docs/university_scoring_report.md)
* **1-Page Note & Pitch Script (Part D):** [`docs/one_page_note.md`](docs/one_page_note.md), [`docs/video_pitch_script.md`](docs/video_pitch_script.md)
