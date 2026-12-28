# 1-Page Project Note: On-Device Campus AI Assistant

## 1. Tools & Stack Used
* **Local SLM (<4B Parameters):** `gemma3:1b` (~1.0B parameters, `Q4_K_M` quantization via Ollama) — runs 100% locally with zero cloud APIs or external data transmission.
* **Local Embedding Model:** `embeddinggemma:latest` (~308M parameters via Ollama) for dense semantic retrieval, combined with lightweight token-overlap scoring for hybrid retrieval.
* **PDF Extraction & Math:** `PyMuPDF` (`pymupdf`) for page-preserving text extraction, `NumPy` for vectorized cosine similarity, `psutil` for live RAM profiling, and Python's standard `http.server` for a zero-dependency local web UI.
* **Document Corpus:** GITAM University (Hyderabad / Deemed-to-be University) B.Tech Computer Science & Engineering Regulations & Syllabus (`data/syllabus.pdf`, 370 pages, 1,280 indexed passages).

## 2. Time Spent Breakdown (~4.5 Hours Total)
* **Local RAG Engine & Citation Pipeline:** ~1.5 hours (PDF chunking with page metadata, local embedding cache, strict grounding prompt, CLI + Web UI).
* **Evaluation Harness & Controlled A/B Experiment:** ~1.0 hour (25-question benchmark creation across easy/hard/out-of-document categories, latency/RAM/hallucination logging, failure root-cause analysis).
* **25-University Scoring Matrix:** ~1.0 hour (collecting public NIRF 2024/2025, NAAC, and AI infrastructure indicators and building the weighted 100-point rubric).
* **Documentation, Packaging & Demo Prep:** ~1.0 hour (README, 10-minute reproducible setup, 1-page note, and 3-minute pitch video).

## 3. Week-1 Plans If Selected
1. **PDF Table & Layout Parser Upgrade:** Replace plain text extraction with table-aware extraction (`pymupdf` table finder / `pdfplumber`) so multi-column credit schemes (L-T-P-C) and elective buckets never break across chunk boundaries.
2. **Multi-Document Campus Pack:** Expand indexing to ingest academic regulations, exam schedules, hostel rules, and placement brochures with document-level filtering.
3. **One-Click Campus Packaging:** Bundle a lightweight installer + pre-cached embedding index so students and faculty can launch the assistant offline in under 2 minutes on standard 8 GB RAM laptops.
4. **Pilot Outreach:** Prepare tailored 1-slide ROI briefs for the top 5 scored private universities (BITS Pilani, VIT, MAHE, SRMIST, Amrita) to kick off campus pilots.
