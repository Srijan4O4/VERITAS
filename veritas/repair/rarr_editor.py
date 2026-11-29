"""RARR (Retrieve/Verify -> Surgical Span Revision) editor per Gao et al. / Tonmoy et al. (arXiv:2401.01313)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from veritas.generation.llm_engine import BaseTextGenerator
from veritas.generation.prompts import build_rarr_rewrite_prompt
from veritas.types import ClaimLabel, ClaimVerification, RetrievedChunk
from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.grounding_nli import HybridGroundingVerifier


class RARRRepairer:
    """Repairs or prunes only contradicted/unsupported claims rather than discarding whole answers."""

    def __init__(
        self,
        generator: BaseTextGenerator,
        verifier: HybridGroundingVerifier,
        max_rewrites: int = 2,
        unknown_token: str = "Unknown",
    ) -> None:
        self.generator = generator
        self.verifier = verifier
        self.max_rewrites = int(max_rewrites)
        self.unknown_token = unknown_token

    def repair(
        self,
        query: str,
        claim_verifications: Sequence[ClaimVerification],
        chunks: Sequence[RetrievedChunk],
        risk_threshold: float,
    ) -> Tuple[str, str, List[str], float]:
        """Attempt surgical repair/pruning on unsupported spans.

        Returns (final_answer, decision, repair_actions, updated_risk).
        """
        if not claim_verifications:
            return self.unknown_token, "abstain", ["abstain_empty_claims"], 1.0

        kept_sentences: List[str] = []
        kept_risks: List[float] = []
        actions: List[str] = []
        rewrites_used = 0
        chunk_lookup = {c.chunk_id: c for c in chunks}

        for cv in claim_verifications:
            if cv.label == ClaimLabel.ENTAILED and cv.claim_risk <= risk_threshold:
                kept_sentences.append(cv.claim.raw_sentence)
                kept_risks.append(cv.claim_risk)
                actions.append(f"keep_claim_{cv.claim.claim_id}")
                continue

            # Try 1 constrained RARR rewrite when a specific supporting chunk exists.
            repaired_ok = False
            best_cid = cv.best_chunk_id or (chunks[0].chunk_id if chunks else None)
            if best_cid and best_cid in chunk_lookup and rewrites_used < self.max_rewrites:
                rewrites_used += 1
                evidence_chunk = chunk_lookup[best_cid]
                msgs = build_rarr_rewrite_prompt(
                    query=query,
                    claim_text=cv.claim.clean_text,
                    evidence_text=evidence_chunk.text,
                    chunk_id=best_cid,
                    unknown_token=self.unknown_token,
                )
                rewritten = self.generator.generate_chat(msgs, max_new_tokens=96, do_sample=False).strip()
                if rewritten and rewritten.lower().strip(" .!") != self.unknown_token.lower():
                    re_claims = split_into_atomic_claims(rewritten, valid_chunk_ids=[c.chunk_id for c in chunks])
                    if re_claims:
                        re_ver = self.verifier.verify_claim(re_claims[0], [evidence_chunk], require_citations=False)
                        if re_ver.label == ClaimLabel.ENTAILED and re_ver.claim_risk <= max(risk_threshold, 0.35):
                            kept_sentences.append(re_claims[0].raw_sentence)
                            kept_risks.append(re_ver.claim_risk)
                            actions.append(f"rewrite_claim_{cv.claim.claim_id}_via_{best_cid}")
                            repaired_ok = True

            if not repaired_ok:
                actions.append(f"prune_claim_{cv.claim.claim_id}_{cv.label.value}")

        if not kept_sentences:
            return self.unknown_token, "abstain", actions + ["abstain_zero_supported_claims"], 1.0

        agg_risk = float(max(kept_risks)) if kept_risks else 1.0
        if agg_risk > risk_threshold:
            return self.unknown_token, "abstain", actions + ["abstain_residual_risk_exceeds_threshold"], agg_risk

        final_text = " ".join(kept_sentences).strip()
        decision = "accept" if all(a.startswith("keep_") for a in actions) else "repair"
        return final_text, decision, actions, agg_risk
