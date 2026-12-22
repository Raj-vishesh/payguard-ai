"""Hybrid Policy RAG Engine (TF-IDF + BM25-style lexical + optional Hugging Face embeddings).

How it works:
1. Chunks markdown policy documents by section (`## Policy ID: ...`), preserving policy IDs.
2. Indexes chunks with TF-IDF cosine similarity and token-overlap BM25-like scoring.
3. If `sentence-transformers` is installed (optional `[hf]` extra), automatically
   blends dense transformer embeddings (`all-MiniLM-L6-v2`) using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from payguard.config import KNOWLEDGE_BASE_DIR

POLICY_ID_RE = re.compile(r"Policy ID:\s*([A-Z]{2,4}-\d{3})")
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass
class PolicyChunk:
    """A single policy section with preserved source metadata."""

    chunk_id: str
    policy_id: str
    title: str
    source_file: str
    text: str


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def load_policy_chunks(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> list[PolicyChunk]:
    """Split markdown policy docs on `## ` headings into citable chunks."""
    chunks: list[PolicyChunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        sections = re.split(r"(?=^## )", raw, flags=re.MULTILINE)
        for idx, section in enumerate(sections):
            section = section.strip()
            if not section.startswith("## "):
                continue
            header = section.splitlines()[0].removeprefix("## ").strip()
            match = POLICY_ID_RE.search(header)
            policy_id = match.group(1) if match else f"{path.stem.upper()}-{idx}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{policy_id}",
                    policy_id=policy_id,
                    title=header,
                    source_file=path.name,
                    text=section,
                )
            )
    return chunks


class PolicyRAGRetriever:
    """Hybrid retriever supporting both offline lexical search and Hugging Face embeddings."""

    def __init__(
        self,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        enable_hf_embeddings: bool = False,
        hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.chunks = load_policy_chunks(kb_dir)
        self.corpus = [f"{c.title}\n{c.text}" for c in self.chunks]

        # 1. TF-IDF index (always available offline)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

        # 2. Lightweight BM25 statistics
        self.doc_tokens = [_tokenize(doc) for doc in self.corpus]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.df: dict[str, int] = {}
        for tokens in self.doc_tokens:
            for tok in set(tokens):
                self.df[tok] = self.df.get(tok, 0) + 1

        # 3. Optional Hugging Face dense transformer embeddings
        self.hf_model = None
        self.dense_embeddings: np.ndarray | None = None
        self.retrieval_mode = "hybrid_lexical (tfidf+bm25)"
        if enable_hf_embeddings:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self.hf_model = SentenceTransformer(hf_model_name)
                self.dense_embeddings = self.hf_model.encode(
                    self.corpus, normalize_embeddings=True
                )
                self.retrieval_mode = f"hybrid_dense_lexical (bm25+tfidf+{hf_model_name})"
            except Exception:
                # Gracefully stay in offline lexical mode if package/model unavailable
                self.hf_model = None
                self.dense_embeddings = None

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_tokens = _tokenize(query)
        n_docs = len(self.doc_tokens)
        scores = np.zeros(n_docs, dtype=float)
        for idx, tokens in enumerate(self.doc_tokens):
            if not tokens:
                continue
            tf_map: dict[str, int] = {}
            for tok in tokens:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self.df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / max(self.avg_dl, 1.0))
                score += idf * (tf * (k1 + 1.0)) / denom
            scores[idx] = score
        return scores

    @staticmethod
    def _rrf_fuse(rankings: list[list[int]], k: int = 20) -> dict[int, float]:
        fused: dict[int, float] = {}
        for ranked in rankings:
            for rank, doc_idx in enumerate(ranked, start=1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
        return fused

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve the top-K policy chunks via Reciprocal Rank Fusion."""
        q_vec = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        bm25_scores = self._bm25_scores(query)

        rankings = [
            np.argsort(-tfidf_scores).tolist(),
            np.argsort(-bm25_scores).tolist(),
        ]

        if self.hf_model is not None and self.dense_embeddings is not None:
            q_emb = self.hf_model.encode([query], normalize_embeddings=True)
            dense_scores = (self.dense_embeddings @ q_emb.T).ravel()
            rankings.append(np.argsort(-dense_scores).tolist())

        fused = self._rrf_fuse(rankings)
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]

        results: list[dict[str, Any]] = []
        for idx, rrf_score in ordered:
            chunk = self.chunks[idx]
            results.append(
                {
                    "policy_id": chunk.policy_id,
                    "title": chunk.title,
                    "source_file": chunk.source_file,
                    "rrf_score": round(float(rrf_score), 4),
                    "snippet": chunk.text[:360].replace("\n", " "),
                    "full_text": chunk.text,
                }
            )
        return results
