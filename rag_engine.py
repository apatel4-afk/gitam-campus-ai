"""
On-Device Campus AI Assistant (Core RAG Engine)
Runs 100% locally using Ollama:
- Generation SLM: gemma3:1b (~1B parameters, strictly < 4B)
- Embeddings: embeddinggemma:latest (~308M parameters)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pymupdf
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gemma3:1b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "embeddinggemma:latest")

DEFAULT_PDF = Path(__file__).parent / "data" / "syllabus.pdf"
INDEX_DIR = Path(__file__).parent / "data"

STOPWORDS = {
    "the", "is", "are", "was", "were", "in", "on", "at", "of", "for", "to",
    "a", "an", "and", "or", "what", "which", "who", "how", "many", "much",
    "does", "do", "did", "with", "from", "by", "this", "that", "be", "can",
    "about", "under", "into", "between", "is", "it", "its", "their", "there",
}

STRICT_SYSTEM_PROMPT = (
    "You are a factual on-device university syllabus assistant. "
    "Answer the question in 1-3 clear, complete sentences using ONLY the provided syllabus excerpts. "
    "Include the exact page citation like [Page X] in your answer. "
    "If the excerpts do NOT contain the answer, reply strictly with: 'Not found in the document.' "
    "Never guess or invent numbers, names, fees, or policies not explicitly shown in the excerpts."
)


@dataclass
class Chunk:
    chunk_id: int
    page: int
    text: str


def tokenize_list(text: str) -> List[str]:
    return [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def extract_chunks(pdf_path: Path, chunk_size: int = 700, overlap: int = 120) -> List[Chunk]:
    """Extract sorted, line-cleaned text page-by-page and snap chunks to word boundaries."""
    doc = pymupdf.open(str(pdf_path))
    chunks: List[Chunk] = []
    cid = 0
    for page_idx in range(len(doc)):
        raw = doc[page_idx].get_text("text", sort=True)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln)
        if not cleaned:
            continue

        start = 0
        n = len(cleaned)
        while start < n:
            end = min(start + chunk_size, n)
            if end < n:
                # Snap end backward to nearest newline or space so words never split
                nl = cleaned.rfind("\n", start + chunk_size // 2, end)
                sp = cleaned.rfind(" ", start + chunk_size // 2, end)
                snap = max(nl, sp)
                if snap > start:
                    end = snap

            snippet = cleaned[start:end].strip()
            if len(snippet) >= 40:
                chunks.append(Chunk(chunk_id=cid, page=page_idx + 1, text=snippet))
                cid += 1
            if end >= n:
                break

            next_start = max(start + 1, end - overlap)
            if next_start < n and cleaned[next_start - 1] not in {" ", "\n"}:
                sp = cleaned.find(" ", next_start)
                if sp != -1 and sp < end:
                    next_start = sp + 1
            start = next_start
    return chunks


def embed_texts(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Embed a list of texts locally via Ollama /api/embed with batch fallback."""
    cleaned_texts = [re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", t)[:1200] or " " for t in texts]
    vectors: List[List[float]] = []
    for i in range(0, len(cleaned_texts), batch_size):
        batch = cleaned_texts[i : i + batch_size]
        resp = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": batch},
            timeout=120,
        )
        if resp.status_code == 200:
            vectors.extend(resp.json()["embeddings"])
        else:
            for single in batch:
                r1 = requests.post(
                    f"{OLLAMA_URL}/api/embed",
                    json={"model": EMBED_MODEL, "input": [single[:700]]},
                    timeout=120,
                )
                r1.raise_for_status()
                vectors.extend(r1.json()["embeddings"])
    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr / norms


class LocalRAG:
    def __init__(
        self,
        pdf_path: Path = DEFAULT_PDF,
        chunk_size: int = 700,
        overlap: int = 120,
        retrieval_mode: Literal["bm25", "dense", "hybrid"] = "bm25",
        top_k: int = 4,
    ):
        self.pdf_path = Path(pdf_path)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.retrieval_mode = retrieval_mode
        self.top_k = top_k

        self.chunks, self.embeddings = self._load_or_build_index(
            need_embeddings=(retrieval_mode in {"dense", "hybrid"})
        )
        self.doc_tfs = [Counter(tokenize_list(c.text)) for c in self.chunks]
        self.doc_lens = [sum(tf.values()) for tf in self.doc_tfs]
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.idf = self._compute_idf()

    def _index_paths(self) -> Tuple[Path, Path]:
        pdf_size = self.pdf_path.stat().st_size
        stem = f"index_v2_{self.pdf_path.stem}_{pdf_size}_c{self.chunk_size}_o{self.overlap}"
        return INDEX_DIR / f"{stem}.json", INDEX_DIR / f"{stem}.npy"

    def _load_or_build_index(self, need_embeddings: bool) -> Tuple[List[Chunk], Optional[np.ndarray]]:
        meta_path, emb_path = self._index_paths()
        if meta_path.exists():
            raw_chunks = json.loads(meta_path.read_text(encoding="utf-8"))
            chunks = [Chunk(**c) for c in raw_chunks]
            if not need_embeddings:
                return chunks, None
            if emb_path.exists():
                return chunks, np.load(str(emb_path))
        else:
            chunks = extract_chunks(self.pdf_path, self.chunk_size, self.overlap)
            meta_path.write_text(
                json.dumps([c.__dict__ for c in chunks], ensure_ascii=False),
                encoding="utf-8",
            )

        if need_embeddings:
            embs = embed_texts([c.text for c in chunks])
            np.save(str(emb_path), embs)
            return chunks, embs
        return chunks, None

    def _compute_idf(self) -> Dict[str, float]:
        n_docs = len(self.doc_tfs)
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                df[term] += 1
        return {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_terms = tokenize_list(query)
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        if not q_terms:
            return scores
        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i] or 1
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f:
                    idf = self.idf.get(term, 0.0)
                    s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_dl))
            scores[i] = s
        max_s = float(scores.max())
        if max_s > 0:
            scores = scores / max_s
        return scores

    def retrieve(self, query: str, query_embedding: Optional[np.ndarray] = None) -> List[Tuple[Chunk, float]]:
        if self.retrieval_mode == "bm25":
            scores = self._bm25_scores(query)
        else:
            if query_embedding is None:
                query_embedding = embed_texts([query])[0]
            dense_scores = self.embeddings @ query_embedding
            if self.retrieval_mode == "dense":
                scores = dense_scores
            else:
                bm25 = self._bm25_scores(query)
                scores = 0.55 * dense_scores + 0.45 * bm25

        top_indices = np.argsort(scores)[::-1][: self.top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]

    def ask(
        self,
        query: str,
        temperature: float = 0.1,
        query_embedding: Optional[np.ndarray] = None,
    ) -> dict:
        t0 = time.perf_counter()
        retrieved = self.retrieve(query, query_embedding=query_embedding)

        context_blocks = []
        for chunk, score in retrieved:
            context_blocks.append(f"[Page {chunk.page}] (score={score:.3f}):\n{chunk.text}")
        context_str = "\n\n---\n\n".join(context_blocks)

        prompt = (
            f"SYLLABUS EXCERPTS:\n{context_str}\n\n"
            f"QUESTION: {query}\n\n"
            "ANSWER (cite [Page X] or say 'Not found in the document.' if absent):"
        )

        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "system": STRICT_SYSTEM_PROMPT,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_ctx": 2560, "num_predict": 200},
            },
            timeout=120,
        )
        resp.raise_for_status()
        answer = resp.json().get("response", "").strip()
        elapsed = time.perf_counter() - t0

        return {
            "question": query,
            "answer": answer,
            "elapsed_sec": round(elapsed, 2),
            "citations": [
                {
                    "page": c.page,
                    "score": round(s, 3),
                    "passage": c.text,
                }
                for c, s in retrieved
            ],
        }
