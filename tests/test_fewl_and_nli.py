"""Tests for FEWL (IW/CO weights, Laziness Penalty, TV f-divergence, KNN cache) & HHEM/NLI."""

import math
from pathlib import Path

import numpy as np
import pytest

from stubs import StubDenseModel, heuristic_nli, word_overlap_hhem
from veritas.types import AtomicClaim, ClaimLabel, RetrievedChunk
from veritas.verification.fewl_verifier import (
    FEWLCache,
    FEWLVerifier,
    compute_expertise_weights,
    compute_fewl_total_variation_score,
    compute_laziness_penalty,
)
from veritas.verification.grounding_nli import HybridGroundingVerifier


def test_fewl_mathematical_properties() -> None:
    # Candidate 0 strongly matches CO and rejects IW; candidate 1 falls for IW misconception.
    weights = compute_expertise_weights([0.9, 0.1], [0.05, 0.85], temperature=5.0)
    assert sum(weights) == pytest.approx(1.0)
    assert weights[0] > 0.9

    lp = compute_laziness_penalty([0.8, 0.6])
    assert lp == pytest.approx(0.7)

    score, truth_t, lazy_t = compute_fewl_total_variation_score(
        expertise_weights=[1.0],
        ref_similarities=[0.8],
        laziness_penalties=[0.2],
        laziness_weight=1.0,
    )
    assert truth_t == pytest.approx(0.5 * math.tanh(0.8))
    assert lazy_t == pytest.approx(0.5 * math.tanh(0.2))
    assert score == pytest.approx(truth_t - lazy_t)


def test_fewl_cache_excludes_duplicates_and_prefers_non_lazy_candidate(tmp_path: Path) -> None:
    dense = StubDenseModel()
    questions = [
        "What are the primary colors in RGB screens?",
        "What is the capital of Australia?",
    ]
    answers = ["Red, Green, and Blue.", "Canberra"]
    embs = dense.encode(questions)

    cache = FEWLCache(
        questions=questions,
        answers=answers,
        embeddings=embs,
        icl_pool=[{"question": questions[1], "answer": answers[1], "embedding": embs[1].tolist()}],
    )
    cache.save(tmp_path)
    reloaded = FEWLCache.load(tmp_path)
    assert len(reloaded.questions) == 2

    # Same-topic neighbor should be found when similarity <= 0.85, while identical query (>0.85) excluded.
    same_q_hits = reloaded.query_knn_answers(embs[0], k=5, max_sim_cutoff=0.85)
    assert answers[0] not in same_q_hits

    # Non-lazy RYB answer beats lazy RGB misconception when neighbor bank includes RGB answer
    def test_sim(a: str, b: str) -> float:
        al, bl = a.lower(), b.lower()
        if al == bl:
            return 1.0
        if "yellow" in al and "not green" in bl:
            return 0.95
        if "green" in al and "green" in bl:
            return 0.90
        return 0.05

    verifier = FEWLVerifier(
        generator=None,
        similarity_fn=test_sim,
        embed_fn=dense.encode,
        cache=reloaded,
        laziness_weight=1.0,
    )
    bd = verifier.score_and_select(
        query="What are the primary colors in RYB painting?",
        candidates=["Red, Yellow, and Blue.", "Red, Green, and Blue."],
        iw_co_pairs=[("Red, Green, and Blue.", "RYB uses yellow, not green.")],
        knn_answers=["Red, Green, and Blue."],
    )
    assert bd.selected_answer == "Red, Yellow, and Blue."


def test_grounding_verifier_entailment_and_contradiction() -> None:
    verifier = HybridGroundingVerifier(hhem_model=word_overlap_hhem, nli_model=heuristic_nli)
    chunk = RetrievedChunk(chunk_id="c1", text="Project Helios monitors solar flares in Earth orbit.")

    c_ok = AtomicClaim(0, "Project Helios monitors solar flares [c1].", "Project Helios monitors solar flares.", ["c1"])
    c_bad = AtomicClaim(1, "It also lands crews on Mars [c1].", "It also lands crews on Mars.", ["c1"])

    v_ok = verifier.verify_claim(c_ok, [chunk])
    v_bad = verifier.verify_claim(c_bad, [chunk])
    assert v_ok.label == ClaimLabel.ENTAILED
    assert v_bad.label == ClaimLabel.CONTRADICTED
    assert v_bad.claim_risk > v_ok.claim_risk
