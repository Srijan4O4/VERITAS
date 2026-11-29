"""Claim-level RAG grounding verification via Vectara HHEM-2.1-Open & DeBERTa-v3 NLI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from veritas.types import AtomicClaim, ClaimLabel, ClaimVerification, RetrievedChunk


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / (np.sum(exps) + 1e-12)


def _clip_pair_text(text: str, max_chars: int = 1200) -> str:
    """Keep NLI/HHEM segment safely within 512-token model window to prevent T5 OOM/truncation."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] or cleaned[:max_chars]


class HybridGroundingVerifier:
    """Combines HHEM-2.1-Open factual consistency with DeBERTa-v3 3-way NLI labels.

    Also exposes a shared symmetric similarity method for FEWL so only one copy
    of HHEM/NLI needs to sit in memory.
    """

    def __init__(
        self,
        hhem_model: Any = None,
        hhem_tokenizer: Any = None,
        nli_model: Any = None,
        nli_tokenizer: Any = None,
        hhem_model_name: str = "vectara/hallucination_evaluation_model",
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        hhem_device: Optional[str] = None,
        entailment_threshold: float = 0.55,
        contradiction_threshold: float = 0.45,
        risk_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.hhem_model = hhem_model
        self.hhem_tokenizer = hhem_tokenizer
        self.nli_model = nli_model
        self.nli_tokenizer = nli_tokenizer
        self.hhem_model_name = hhem_model_name
        self.nli_model_name = nli_model_name
        self.device = device
        self.hhem_device = hhem_device or device
        self.entailment_threshold = float(entailment_threshold)
        self.contradiction_threshold = float(contradiction_threshold)
        self.risk_weights = risk_weights or {
            "hhem_risk": 0.45,
            "contradiction": 0.40,
            "uncited_penalty": 0.15,
        }

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "HybridGroundingVerifier":
        ver = cfg.get("verification", {})
        return cls(
            hhem_model_name=ver.get("hhem_model", "vectara/hallucination_evaluation_model"),
            nli_model_name=ver.get("nli_model", "cross-encoder/nli-deberta-v3-small"),
            device=ver.get("device", "cpu"),
            hhem_device=ver.get("hhem_device"),
            entailment_threshold=float(ver.get("entailment_threshold", 0.55)),
            contradiction_threshold=float(ver.get("contradiction_threshold", 0.45)),
            risk_weights=ver.get("rag_risk_weights"),
        )

    def _ensure_hhem(self) -> None:
        if self.hhem_model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.hhem_model = AutoModelForSequenceClassification.from_pretrained(
            self.hhem_model_name,
            trust_remote_code=True,
        )
        self.hhem_model.to(self.hhem_device)
        self.hhem_model.eval()
        if not hasattr(self.hhem_model, "predict"):
            self.hhem_tokenizer = AutoTokenizer.from_pretrained(self.hhem_model_name, trust_remote_code=True)

    def _ensure_nli(self) -> None:
        if self.nli_model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
        self.nli_model.to(self.device)
        self.nli_model.eval()

    def score_hhem(self, premise: str, hypothesis: str) -> float:
        """Score factual consistency in [0, 1] (higher = more consistent with premise)."""
        if not premise.strip() or not hypothesis.strip():
            return 0.0
        self._ensure_hhem()

        import torch

        if hasattr(self.hhem_model, "predict") and self.hhem_tokenizer is None:
            pair = (_clip_pair_text(premise), _clip_pair_text(hypothesis))
            with torch.no_grad():
                preds = self.hhem_model.predict([pair])
            return float(np.clip(float(preds[0]), 0.0, 1.0))

        # Support lightweight function/callable test doubles.
        if callable(self.hhem_model) and not isinstance(self.hhem_model, torch.nn.Module) and self.hhem_tokenizer is None:
            return float(np.clip(float(self.hhem_model(premise, hypothesis)), 0.0, 1.0))

        inputs = self.hhem_tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.hhem_model(**inputs).logits[0].detach().cpu().numpy()

        probs = _softmax(logits)
        id2label = getattr(getattr(self.hhem_model, "config", None), "id2label", {}) or {}
        for idx, name in id2label.items():
            lowered = str(name).lower()
            if "consistent" in lowered or "entail" in lowered or "factual" in lowered:
                return float(probs[int(idx)])
        return float(probs[-1]) if len(probs) >= 2 else float(1.0 / (1.0 + np.exp(-logits[0])))

    def score_nli_probs(self, premise: str, hypothesis: str) -> Tuple[float, float, float]:
        """Return (entailment, neutral, contradiction) probabilities summing to ~1.0."""
        if not premise.strip() or not hypothesis.strip():
            return 0.0, 1.0, 0.0
        self._ensure_nli()

        if callable(self.nli_model) and self.nli_tokenizer is None:
            ent, neu, con = self.nli_model(premise, hypothesis)
            return float(ent), float(neu), float(con)

        import torch

        inputs = self.nli_tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.nli_model(**inputs).logits[0].detach().cpu().numpy()

        probs = _softmax(logits)
        id2label = getattr(getattr(self.nli_model, "config", None), "id2label", {}) or {}
        ent = neu = con = 0.0
        mapped = False
        for idx, label_name in id2label.items():
            low = str(label_name).lower()
            p = float(probs[int(idx)])
            if "entail" in low:
                ent = p
                mapped = True
            elif "contradict" in low:
                con = p
                mapped = True
            elif "neutral" in low:
                neu = p
                mapped = True

        if not mapped and len(probs) == 3:
            con, ent, neu = float(probs[0]), float(probs[1]), float(probs[2])
        return ent, neu, con

    def score_hhem_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 8,
    ) -> List[float]:
        """Score a batch of (premise, hypothesis) pairs in [0, 1] with deduplication."""
        if not pairs:
            return []
        self._ensure_hhem()

        import torch

        results = [0.0] * len(pairs)
        unique_pairs: Dict[Tuple[str, str], List[int]] = {}
        for idx, (prem, hyp) in enumerate(pairs):
            p_clean = _clip_pair_text(prem)
            h_clean = _clip_pair_text(hyp)
            if not p_clean or not h_clean:
                continue
            unique_pairs.setdefault((p_clean, h_clean), []).append(idx)

        if not unique_pairs:
            return results

        keys = list(unique_pairs.keys())
        safe_bs = max(1, min(int(batch_size), 8))
        if hasattr(self.hhem_model, "predict") and self.hhem_tokenizer is None:
            scored: List[float] = []
            for start in range(0, len(keys), safe_bs):
                chunk = keys[start : start + safe_bs]
                try:
                    with torch.no_grad():
                        preds = self.hhem_model.predict(chunk)
                    scored.extend(float(np.clip(float(val), 0.0, 1.0)) for val in preds)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for p_one, h_one in chunk:
                        with torch.no_grad():
                            pred_one = self.hhem_model.predict([(p_one, h_one)])
                        scored.append(float(np.clip(float(pred_one[0]), 0.0, 1.0)))
        else:
            scored = [self.score_hhem(p, h) for p, h in keys]

        for (p_clean, h_clean), val in zip(keys, scored):
            for idx in unique_pairs[(p_clean, h_clean)]:
                results[idx] = val
        return results

    def score_text_similarity(self, text_a: str, text_b: str) -> float:
        """Symmetric semantic factual similarity in [0, 1] used by FEWL & CoVe."""
        s1 = self.score_hhem(text_a, text_b)
        s2 = self.score_hhem(text_b, text_a)
        return float(0.5 * (s1 + s2))

    def verify_claim(
        self,
        claim: AtomicClaim,
        chunks: Sequence[RetrievedChunk],
        require_citations: bool = True,
    ) -> ClaimVerification:
        """Verify one atomic claim against cited chunks (or all chunks if uncited)."""
        if not chunks:
            return ClaimVerification(
                claim=claim,
                label=ClaimLabel.NEUTRAL,
                hhem_score=0.0,
                entailment_prob=0.0,
                neutral_prob=1.0,
                contradiction_prob=0.0,
                claim_risk=1.0,
            )

        chunk_by_id = {c.chunk_id: c for c in chunks}
        target_chunks = (
            [chunk_by_id[cid] for cid in claim.cited_chunk_ids if cid in chunk_by_id]
            if claim.cited_chunk_ids
            else list(chunks)
        )
        if not target_chunks:
            target_chunks = list(chunks)

        best_chunk = target_chunks[0]
        best_ent = -1.0
        best_neu = 1.0
        best_con = 0.0
        best_hhem = 0.0

        for chunk in target_chunks:
            hhem = self.score_hhem(chunk.text, claim.clean_text)
            ent, neu, con = self.score_nli_probs(chunk.text, claim.clean_text)
            support_score = 0.5 * hhem + 0.5 * ent - 0.5 * con
            best_support = 0.5 * best_hhem + 0.5 * best_ent - 0.5 * best_con
            if best_ent < 0.0 or support_score > best_support:
                best_chunk = chunk
                best_hhem = hhem
                best_ent = ent
                best_neu = neu
                best_con = con

        if best_con >= self.contradiction_threshold and best_con > best_ent:
            label = ClaimLabel.CONTRADICTED
        elif best_ent >= self.entailment_threshold and best_hhem >= 0.45:
            label = ClaimLabel.ENTAILED
        else:
            label = ClaimLabel.NEUTRAL

        w_hhem = float(self.risk_weights.get("hhem_risk", 0.45))
        w_con = float(self.risk_weights.get("contradiction", 0.40))
        w_uncited = float(self.risk_weights.get("uncited_penalty", 0.15))

        uncited_missing = 1.0 if (require_citations and not claim.cited_chunk_ids) else 0.0
        # Penalize neutral claims lightly if entailment failed and HHEM is weak.
        risk = (
            w_hhem * (1.0 - best_hhem)
            + w_con * best_con
            + w_uncited * uncited_missing
            + 0.10 * max(0.0, 1.0 - best_ent - best_con)
        )
        risk = float(np.clip(risk, 0.0, 1.0))

        return ClaimVerification(
            claim=claim,
            label=label,
            hhem_score=float(best_hhem),
            entailment_prob=float(best_ent),
            neutral_prob=float(best_neu),
            contradiction_prob=float(best_con),
            claim_risk=risk,
            best_chunk_id=best_chunk.chunk_id,
            best_chunk_text=best_chunk.text,
        )

    def verify_claims(
        self,
        claims: Sequence[AtomicClaim],
        chunks: Sequence[RetrievedChunk],
        require_citations: bool = True,
    ) -> List[ClaimVerification]:
        return [self.verify_claim(c, chunks, require_citations=require_citations) for c in claims]
