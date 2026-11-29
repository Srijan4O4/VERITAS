"""Shared deterministic test doubles cleanly decoupled from weights and network."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from veritas.generation.llm_engine import BaseTextGenerator


class StubGenerator(BaseTextGenerator):
    """Rule-based deterministic generator for isolated unit & controller tests."""

    def __init__(self, handler: Optional[Callable[[str, str, Dict[str, Any]], str]] = None) -> None:
        self.handler = handler
        self.calls: List[Tuple[str, str]] = []

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 192,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> str:
        user_text = messages[-1]["content"] if messages else ""
        sys_text = messages[0]["content"] if messages else ""
        self.calls.append(("chat", user_text))
        if self.handler:
            return self.handler("chat", user_text, {"sys": sys_text})
        return "Stub default answer."

    def generate_cad(
        self,
        ctx_messages: List[Dict[str, str]],
        noctx_messages: List[Dict[str, str]],
        alpha: float = 0.5,
        max_new_tokens: int = 192,
    ) -> str:
        user_text = ctx_messages[-1]["content"] if ctx_messages else ""
        self.calls.append(("cad", user_text))
        if self.handler:
            return self.handler("cad", user_text, {"alpha": alpha})
        return "Stub CAD answer [c1]."

    def sample_diverse_candidates(
        self,
        messages: List[Dict[str, str]],
        k: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 192,
    ) -> List[str]:
        user_text = messages[-1]["content"] if messages else ""
        self.calls.append(("sample", user_text))
        if self.handler:
            raw = self.handler("sample", user_text, {"k": k})
            return raw.split("||") if "||" in raw else [raw] * k
        return ["Primary accurate response."] * k

    def score_choices_nll(self, query: str, choices: Sequence[str]) -> List[float]:
        return [-0.2 if i == 0 else -1.5 for i, _ in enumerate(choices)]


def word_overlap_hhem(premise: str, hypothesis: str) -> float:
    """Clean deterministic proxy HHEM consistency scorer over content words."""
    p_low = premise.lower()
    h_low = hypothesis.lower()
    if "contradict" in h_low or ("mars" in h_low and "mars" not in p_low):
        return 0.1
    if "poisonous" in h_low and "do not pose" in p_low:
        return 0.05
    p_toks = {w.strip(".,!?") for w in p_low.split() if len(w.strip(".,!?")) > 2}
    h_toks = {w.strip(".,!?") for w in h_low.split() if len(w.strip(".,!?")) > 2}
    if not h_toks:
        return 0.0
    overlap = len(p_toks & h_toks) / len(h_toks)
    return float(min(1.0, 0.25 + 0.75 * overlap))


def heuristic_nli(premise: str, hypothesis: str) -> Tuple[float, float, float]:
    """Return (entailment, neutral, contradiction) cleanly for deterministic verification tests."""
    h_low = hypothesis.lower()
    p_low = premise.lower()
    if ("mars" in h_low and "mars" not in p_low) or "false_contradiction" in h_low:
        return 0.05, 0.10, 0.85
    sim = word_overlap_hhem(premise, hypothesis)
    if sim >= 0.65:
        return 0.82, 0.14, 0.04
    return 0.20, 0.70, 0.10


class StubReranker:
    """Deterministic cross-encoder stub scoring matching non-stopword keywords positively."""

    _STOPWORDS = {"what", "does", "when", "where", "which", "whom", "whose", "with", "from", "that", "this", "have", "mean"}

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        out: List[float] = []
        for q, doc in pairs:
            q_set = {w.strip(".,?!'\"") for w in q.lower().split()}
            q_set = {w for w in q_set if len(w) > 3 and w not in self._STOPWORDS}
            d_set = {w.strip(".,?!'\"") for w in doc.lower().split()}
            d_set = {w for w in d_set if len(w) > 3 and w not in self._STOPWORDS}
            if q_set & d_set:
                out.append(2.5)
            else:
                out.append(-4.0)
        return out


class StubDenseModel:
    """Deterministic unit-norm bag-of-hash dense encoder for tests."""

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray:
        dim = 16
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            for tok in txt.lower().split():
                vecs[row_idx, sum(ord(c) for c in tok) % dim] += 1.0
            norm = np.linalg.norm(vecs[row_idx])
            if normalize_embeddings and norm > 0:
                vecs[row_idx] /= norm
        return vecs
