"""Hybrid BM25 + dense + cross-encoder retrieval with relevance gating (tau_rel)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from veritas.types import RetrievedChunk, RouteType


def logit_to_relevance_prob(score: float) -> float:
    """Convert raw cross-encoder logit to calibrated (0, 1) probability via sigmoid."""
    clamped = max(-30.0, min(30.0, float(score)))
    return float(1.0 / (1.0 + math.exp(-clamped)))


def _simple_tokenize(text: str) -> List[str]:
    return [tok for tok in text.lower().split() if tok]


class RelevanceGatedRetriever:
    """Hybrid dense + BM25 retriever with cross-encoder relevance filtering.

    Prevents irrelevant passages from poisoning conceptual/parametric queries
    by routing to RouteType.PARAMETRIC whenever max(relevance_prob) < tau_rel.
    """

    def __init__(
        self,
        corpus_passages: Optional[List[Dict[str, Any]]] = None,
        dense_model: Any = None,
        reranker_model: Any = None,
        dense_embeddings_path: Optional[str | Path] = None,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        top_k_retrieve: int = 20,
        top_k_final: int = 3,
        rrf_k: int = 60,
        tau_rel: float = 0.35,
    ) -> None:
        self.corpus_passages = corpus_passages or []
        self.dense_model = dense_model
        self.reranker_model = reranker_model
        self.dense_model_name = dense_model_name
        self.reranker_model_name = reranker_model_name
        self.device = device
        self.top_k_retrieve = top_k_retrieve
        self.top_k_final = top_k_final
        self.rrf_k = rrf_k
        self.tau_rel = float(tau_rel)

        self._bm25 = None
        self._dense_embeddings: Optional[np.ndarray] = None
        self._dense_embeddings_path = Path(dense_embeddings_path) if dense_embeddings_path else None
        self._init_indices()

    def _init_indices(self) -> None:
        if not self.corpus_passages:
            return
        from rank_bm25 import BM25Okapi

        tokenized = [_simple_tokenize(str(p.get("text", ""))) for p in self.corpus_passages]
        self._bm25 = BM25Okapi(tokenized)

        if self._dense_embeddings_path and self._dense_embeddings_path.exists():
            arr = np.load(self._dense_embeddings_path)
            if len(arr) == len(self.corpus_passages):
                norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
                self._dense_embeddings = arr / norms

    @classmethod
    def from_corpus_file(
        cls,
        corpus_path: Optional[str | Path],
        cfg: Dict[str, Any],
        dense_model: Any = None,
        reranker_model: Any = None,
    ) -> "RelevanceGatedRetriever":
        """Load JSONL corpus if present and build configured retriever."""
        passages: List[Dict[str, Any]] = []
        if corpus_path and Path(corpus_path).exists():
            with Path(corpus_path).open("r", encoding="utf-8") as handle:
                passages = [json.loads(line) for line in handle if line.strip()]
        ret_cfg = cfg.get("retrieval", {})
        return cls(
            corpus_passages=passages,
            dense_model=dense_model,
            reranker_model=reranker_model,
            dense_embeddings_path=ret_cfg.get("dense_embeddings_path"),
            dense_model_name=ret_cfg.get("dense_model", "BAAI/bge-small-en-v1.5"),
            reranker_model_name=ret_cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device=ret_cfg.get("device", "cpu"),
            top_k_retrieve=int(ret_cfg.get("top_k_retrieve", 20)),
            top_k_final=int(ret_cfg.get("top_k_final", 3)),
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
            tau_rel=float(ret_cfg.get("tau_rel", 0.35)),
        )

    def _ensure_dense_model(self) -> Any:
        if self.dense_model is None:
            from sentence_transformers import SentenceTransformer

            self.dense_model = SentenceTransformer(self.dense_model_name, device=self.device)
        return self.dense_model

    def _ensure_reranker_model(self) -> Any:
        if self.reranker_model is None:
            from sentence_transformers import CrossEncoder

            self.reranker_model = CrossEncoder(self.reranker_model_name, device=self.device)
        return self.reranker_model

    def _ensure_corpus_embeddings(self) -> Optional[np.ndarray]:
        if self._dense_embeddings is None and self.corpus_passages:
            model = self._ensure_dense_model()
            texts = [str(p.get("text", "")) for p in self.corpus_passages]
            emb = np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
            self._dense_embeddings = emb
        return self._dense_embeddings

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Expose normalized dense embeddings cleanly for shared FEWL KNN queries."""
        model = self._ensure_dense_model()
        emb = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def _score_pairs(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        reranker = self._ensure_reranker_model()
        pairs = [(query, text) for text in texts]
        raw = reranker.predict(pairs)
        return [float(val) for val in raw]

    def retrieve_and_gate(
        self,
        query: str,
        provided_context: Optional[Sequence[str]] = None,
        allow_corpus_retrieval: bool = True,
        force_accept_provided: bool = True,
    ) -> Tuple[RouteType, List[RetrievedChunk], List[RetrievedChunk]]:
        """Retrieve and filter passages, returning (route, accepted_chunks, dropped_chunks)."""
        if provided_context:
            clean_texts = [str(c).strip() for c in provided_context if str(c).strip()]
            scores: List[float] = []
            if clean_texts and self.reranker_model is not None:
                scores = self._score_pairs(query, clean_texts)
            else:
                scores = [5.0] * len(clean_texts)

            accepted: List[RetrievedChunk] = []
            dropped: List[RetrievedChunk] = []
            for idx, (text, score) in enumerate(zip(clean_texts, scores), start=1):
                prob = logit_to_relevance_prob(score)
                chunk = RetrievedChunk(
                    chunk_id=f"c{idx}",
                    text=text,
                    title=f"Context {idx}",
                    raw_score=score,
                    rerank_score=score,
                    relevance_prob=prob,
                    source="provided",
                )
                if force_accept_provided or prob >= self.tau_rel:
                    accepted.append(chunk)
                else:
                    dropped.append(chunk)

            route = RouteType.RAG if accepted else RouteType.PARAMETRIC
            return route, accepted, dropped

        if not allow_corpus_retrieval or not self.corpus_passages or self._bm25 is None:
            return RouteType.PARAMETRIC, [], []

        bm25_scores = self._bm25.get_scores(_simple_tokenize(query))
        bm25_top = np.argsort(bm25_scores)[::-1][: self.top_k_retrieve]

        rrf_scores: Dict[int, float] = {}
        for rank, doc_idx in enumerate(bm25_top):
            rrf_scores[int(doc_idx)] = rrf_scores.get(int(doc_idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        emb_matrix = self._ensure_corpus_embeddings()
        if emb_matrix is not None:
            q_emb = self.encode_texts([query])[0]
            dense_scores = emb_matrix @ q_emb
            dense_top = np.argsort(dense_scores)[::-1][: self.top_k_retrieve]
            for rank, doc_idx in enumerate(dense_top):
                rrf_scores[int(doc_idx)] = rrf_scores.get(int(doc_idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        candidate_indices = [
            idx for idx, _ in sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[: self.top_k_retrieve]
        ]
        candidate_texts = [str(self.corpus_passages[idx].get("text", "")) for idx in candidate_indices]
        rerank_scores = self._score_pairs(query, candidate_texts)

        ranked: List[RetrievedChunk] = []
        for idx, rerank_score in zip(candidate_indices, rerank_scores):
            doc = self.corpus_passages[idx]
            ranked.append(
                RetrievedChunk(
                    chunk_id="",
                    text=str(doc.get("text", "")),
                    title=str(doc.get("title", f"Doc {idx}")),
                    raw_score=float(rrf_scores[idx]),
                    rerank_score=float(rerank_score),
                    relevance_prob=logit_to_relevance_prob(rerank_score),
                    source="corpus",
                )
            )
        ranked.sort(key=lambda item: item.rerank_score, reverse=True)
        top_candidates = ranked[: self.top_k_final]

        accepted = []
        dropped = []
        next_cid = 1
        for chunk in top_candidates:
            if chunk.relevance_prob >= self.tau_rel:
                chunk.chunk_id = f"c{next_cid}"
                next_cid += 1
                accepted.append(chunk)
            else:
                chunk.chunk_id = f"dropped_{len(dropped) + 1}"
                dropped.append(chunk)

        route = RouteType.RAG if accepted else RouteType.PARAMETRIC
        return route, accepted, dropped


def audit_retrieval_recall(
    queries_and_answers: Sequence[Tuple[str, List[str]]],
    retriever: RelevanceGatedRetriever,
    normalizer: Callable[[str], str],
) -> Dict[str, float]:
    """Audit standalone retrieval Recall@k and acceptance rate before blaming generation."""
    total = len(queries_and_answers)
    if total == 0:
        return {"total": 0, "recall_at_k": 0.0, "acceptance_rate": 0.0}

    hits = 0
    accepted_count = 0
    for query, gold_answers in queries_and_answers:
        route, accepted, _ = retriever.retrieve_and_gate(query, provided_context=None, allow_corpus_retrieval=True)
        if route == RouteType.RAG and accepted:
            accepted_count += 1
        joined = normalizer(" ".join(c.text for c in accepted))
        if any(normalizer(ans) and normalizer(ans) in joined for ans in gold_answers):
            hits += 1

    return {
        "total": float(total),
        "recall_at_k": hits / total,
        "acceptance_rate": accepted_count / total,
    }
