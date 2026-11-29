"""FEWL (Factualness Evaluations via Weighting LLMs) per Wei et al. (arXiv:2402.10412v2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from veritas.generation.llm_engine import BaseTextGenerator
from veritas.generation.prompts import build_iw_co_prompt, parse_iw_co_pairs
from veritas.types import FEWLBreakdown


def compute_expertise_weights(
    max_co_sims: Sequence[float],
    max_iw_sims: Sequence[float],
    temperature: float = 5.0,
) -> List[float]:
    """Estimate reference/candidate inverse expertise weights lambda_i from IW/CO discrepancy.

    r_i(x) = max_k Sim(h_i, CO_k) - max_k Sim(h_i, IW_k), lambda_i = softmax(T * r_i).
    """
    n = len(max_co_sims)
    if n == 0:
        return []
    if len(max_iw_sims) != n:
        raise ValueError("max_co_sims and max_iw_sims must have equal length.")

    raw_scores = np.array([float(co) - float(iw) for co, iw in zip(max_co_sims, max_iw_sims)], dtype=np.float64)
    scaled = temperature * (raw_scores - np.max(raw_scores))
    exps = np.exp(scaled)
    weights = exps / (np.sum(exps) + 1e-12)
    return [float(w) for w in weights]


def compute_laziness_penalty(neighbor_similarities: Sequence[float]) -> float:
    """Compute Laziness-Penalty_i(x) = (1/K) * sum_k Sim(y, h_i(x_KNN-k))."""
    if not neighbor_similarities:
        return 0.0
    return float(sum(float(s) for s in neighbor_similarities) / len(neighbor_similarities))


def compute_fewl_total_variation_score(
    expertise_weights: Sequence[float],
    ref_similarities: Sequence[float],
    laziness_penalties: Sequence[float],
    laziness_weight: float = 1.0,
) -> Tuple[float, float, float]:
    """Evaluate expertise-weighted FEWL objective (Section 3.1 Eq. 2) under Total Variation.

    Returns (overall_fewl, weighted_truthfulness, weighted_laziness).
    Invariant to candidate pool size N because weights sum to 1.0.
    """
    n = len(expertise_weights)
    if n == 0 or len(ref_similarities) != n or len(laziness_penalties) != n:
        return 0.0, 0.0, 0.0

    w_sum = sum(float(w) for w in expertise_weights) + 1e-12
    weighted_truth = 0.0
    weighted_lazy = 0.0
    for lam_i, sim_ref, lp_i in zip(expertise_weights, ref_similarities, laziness_penalties):
        norm_w = float(lam_i) / w_sum
        weighted_truth += norm_w * (0.5 * math.tanh(float(sim_ref)))
        weighted_lazy += norm_w * (float(laziness_weight) * 0.5 * math.tanh(float(lp_i)))

    return float(weighted_truth - weighted_lazy), float(weighted_truth), float(weighted_lazy)


class FEWLCache:
    """Disk-backed KNN question bank + top-FEWL ICL exemplars built purely on train_pool."""

    def __init__(
        self,
        questions: Optional[List[str]] = None,
        answers: Optional[List[str]] = None,
        embeddings: Optional[np.ndarray] = None,
        icl_pool: Optional[List[Dict[str, Any]]] = None,
        iw_co_cache: Optional[Dict[str, List[Tuple[str, str]]]] = None,
    ) -> None:
        self.questions = questions or []
        self.answers = answers or []
        self.embeddings = embeddings
        self.icl_pool = icl_pool or []
        self.iw_co_cache = iw_co_cache or {}

    @classmethod
    def load(cls, cache_dir: str | Path) -> "FEWLCache":
        root = Path(cache_dir)
        meta_path = root / "knn_bank.jsonl"
        emb_path = root / "knn_embeddings.npy"
        icl_path = root / "icl_bank.jsonl"
        iw_path = root / "iw_co_cache.json"

        questions: List[str] = []
        answers: List[str] = []
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    questions.append(str(row["question"]))
                    answers.append(str(row["answer"]))

        embeddings = np.load(emb_path) if emb_path.exists() else None
        if embeddings is not None and len(embeddings) != len(questions):
            embeddings = None

        icl_pool: List[Dict[str, Any]] = []
        if icl_path.exists():
            with icl_path.open("r", encoding="utf-8") as handle:
                icl_pool = [json.loads(line) for line in handle if line.strip()]

        iw_co_cache: Dict[str, List[Tuple[str, str]]] = {}
        if iw_path.exists():
            with iw_path.open("r", encoding="utf-8") as handle:
                raw_iw = json.load(handle)
            iw_co_cache = {k: [(pair[0], pair[1]) for pair in v] for k, v in raw_iw.items()}

        return cls(
            questions=questions,
            answers=answers,
            embeddings=embeddings,
            icl_pool=icl_pool,
            iw_co_cache=iw_co_cache,
        )

    def save(self, cache_dir: str | Path) -> None:
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        with (root / "knn_bank.jsonl").open("w", encoding="utf-8") as handle:
            for q, a in zip(self.questions, self.answers):
                handle.write(json.dumps({"question": q, "answer": a}, ensure_ascii=False) + "\n")
        if self.embeddings is not None:
            np.save(root / "knn_embeddings.npy", self.embeddings)
        with (root / "icl_bank.jsonl").open("w", encoding="utf-8") as handle:
            for item in self.icl_pool:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (root / "iw_co_cache.json").open("w", encoding="utf-8") as handle:
            json.dump(self.iw_co_cache, handle, ensure_ascii=False, indent=2)

    def query_knn_answers(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        max_sim_cutoff: float = 0.85,
    ) -> List[str]:
        """Fetch top-K neighboring questions' answers excluding exact near-duplicates (> 0.85)."""
        if self.embeddings is None or len(self.answers) == 0:
            return []
        q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-12)
        sims = self.embeddings @ q_norm
        order = np.argsort(sims)[::-1]
        selected: List[str] = []
        for idx in order:
            sim_val = float(sims[idx])
            if sim_val > max_sim_cutoff:
                continue
            selected.append(self.answers[int(idx)])
            if len(selected) >= k:
                break
        return selected

    def select_icl_examples(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        max_sim_cutoff: float = 0.85,
    ) -> List[Tuple[str, str]]:
        """Retrieve top-K nearest high-FEWL exemplars for 5-shot FEWL-ICL."""
        if not self.icl_pool:
            return []
        embs = np.array([item["embedding"] for item in self.icl_pool if "embedding" in item], dtype=np.float32)
        if len(embs) != len(self.icl_pool):
            return [(item["question"], item["answer"]) for item in self.icl_pool[:k]]

        q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-12)
        sims = embs @ q_norm
        order = np.argsort(sims)[::-1]
        out: List[Tuple[str, str]] = []
        for idx in order:
            if float(sims[idx]) > max_sim_cutoff:
                continue
            row = self.icl_pool[int(idx)]
            out.append((str(row["question"]), str(row["answer"])))
            if len(out) >= k:
                break
        return out


class FEWLVerifier:
    """Reference-free FEWL scorer & reranker adapted for 100% local single-LLM operation."""

    def __init__(
        self,
        generator: Optional[BaseTextGenerator],
        similarity_fn: Callable[[str, str], float],
        embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        cache: Optional[FEWLCache] = None,
        iw_co_k: int = 6,
        knn_k: int = 5,
        knn_max_sim: float = 0.85,
        laziness_weight: float = 0.5,
        batch_similarity_fn: Optional[Callable[[Sequence[Tuple[str, str]]], List[float]]] = None,
    ) -> None:
        self.generator = generator
        self.similarity_fn = similarity_fn
        self.batch_similarity_fn = batch_similarity_fn
        self.embed_fn = embed_fn
        self.cache = cache or FEWLCache()
        self.iw_co_k = int(iw_co_k)
        self.knn_k = int(knn_k)
        self.knn_max_sim = float(knn_max_sim)
        self.laziness_weight = float(laziness_weight)

    def _compute_pair_matrix(self, left: Sequence[str], right: Sequence[str]) -> Dict[Tuple[str, str], float]:
        """Compute similarities across all unique (a, b) pairs in one batched call when supported."""
        unique_left = list(dict.fromkeys(left))
        unique_right = list(dict.fromkeys(right))
        pairs = [(a, b) for a in unique_left for b in unique_right if a != b]
        scores_map: Dict[Tuple[str, str], float] = {(a, a): 1.0 for a in set(unique_left) & set(unique_right)}
        if not pairs:
            return scores_map
        if self.batch_similarity_fn is not None:
            vals = self.batch_similarity_fn(pairs)
            for pair, v in zip(pairs, vals):
                scores_map[pair] = float(v)
        else:
            for pair in pairs:
                scores_map[pair] = float(self.similarity_fn(pair[0], pair[1]))
        return scores_map

    def _get_iw_co_pairs(self, query: str) -> List[Tuple[str, str]]:
        cached = self.cache.iw_co_cache.get(query)
        if cached:
            return cached
        if self.generator is None:
            return []
        msgs = build_iw_co_prompt(query, k=self.iw_co_k)
        raw = self.generator.generate_chat(msgs, max_new_tokens=140, do_sample=False)
        pairs = parse_iw_co_pairs(raw)
        if pairs:
            self.cache.iw_co_cache[query] = pairs
        return pairs

    def get_icl_examples(self, query: str, shots: int = 5) -> List[Tuple[str, str]]:
        if not self.cache.icl_pool or self.embed_fn is None:
            return []
        q_emb = self.embed_fn([query])[0]
        return self.cache.select_icl_examples(q_emb, k=shots, max_sim_cutoff=self.knn_max_sim)

    def score_and_select(
        self,
        query: str,
        candidates: Sequence[str],
        iw_co_pairs: Optional[List[Tuple[str, str]]] = None,
        knn_answers: Optional[List[str]] = None,
    ) -> FEWLBreakdown:
        """Compute FEWL expertise weights + Laziness Penalty across candidates and return best."""
        clean_cands = [c.strip() for c in candidates if c and c.strip()]
        if not clean_cands:
            return FEWLBreakdown(selected_answer="Unknown", selected_fewl_score=-1.0)

        pairs = iw_co_pairs if iw_co_pairs is not None else self._get_iw_co_pairs(query)
        used_cache = False
        if knn_answers is None and self.cache.embeddings is not None and self.embed_fn is not None:
            q_emb = self.embed_fn([query])[0]
            knn_answers = self.cache.query_knn_answers(q_emb, k=self.knn_k, max_sim_cutoff=self.knn_max_sim)
            used_cache = len(knn_answers) > 0
        neighbors = knn_answers or []

        co_texts = [co for _, co in pairs]
        iw_texts = [iw for iw, _ in pairs]
        sim_cache = self._compute_pair_matrix(
            left=clean_cands,
            right=list(clean_cands) + co_texts + iw_texts + list(neighbors),
        )

        max_co_sims: List[float] = []
        max_iw_sims: List[float] = []
        for cand in clean_cands:
            if pairs:
                co_s = max(sim_cache[(cand, co)] for co in co_texts)
                iw_s = max(sim_cache[(cand, iw)] for iw in iw_texts)
            else:
                co_s, iw_s = 0.5, 0.0
            max_co_sims.append(co_s)
            max_iw_sims.append(iw_s)

        lambdas = compute_expertise_weights(max_co_sims, max_iw_sims)

        candidate_scores: List[float] = []
        candidate_truths: List[float] = []
        candidate_lazies: List[float] = []
        for cand in clean_cands:
            ref_sims = [sim_cache[(cand, ref_ans)] for ref_ans in clean_cands]
            if neighbors:
                lp_val = compute_laziness_penalty([sim_cache[(cand, nb)] for nb in neighbors])
                lp_list = [lp_val] * len(clean_cands)
            else:
                lp_list = [0.0] * len(clean_cands)

            total, mean_t, mean_l = compute_fewl_total_variation_score(
                lambdas,
                ref_sims,
                lp_list,
                laziness_weight=self.laziness_weight,
            )
            candidate_scores.append(total)
            candidate_truths.append(mean_t)
            candidate_lazies.append(mean_l)

        best_idx = int(np.argmax(candidate_scores))
        return FEWLBreakdown(
            selected_answer=clean_cands[best_idx],
            selected_fewl_score=float(candidate_scores[best_idx]),
            candidate_answers=clean_cands,
            candidate_fewl_scores=[float(s) for s in candidate_scores],
            expertise_weights=lambdas,
            truthfulness_term=float(candidate_truths[best_idx]),
            laziness_penalty_term=float(candidate_lazies[best_idx]),
            iw_pairs_count=len(pairs),
            knn_neighbors_used=len(neighbors),
            used_cache=used_cache,
        )
