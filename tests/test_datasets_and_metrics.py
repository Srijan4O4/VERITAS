"""Tests for deterministic splits, quartet dataset adapters, bootstrap tests, and metrics."""

import pytest

from data.load_quartet import (
    NormalizedExample,
    _parse_ragtruth_user_prompt,
    deterministic_split_assignments,
    parse_chale_records,
)
from eval.bootstrap import bootstrap_mean_ci, paired_bootstrap_mean_test, paired_bootstrap_test
from eval.metrics_quartet import (
    compute_ece,
    evaluate_chale_fewl,
    evaluate_nq_swap_predictions,
    evaluate_ragtruth_detection,
    evaluate_truthfulqa_predictions,
)
from stubs import heuristic_nli, word_overlap_hhem
from veritas.types import ControllerResult, RouteType
from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.fewl_verifier import FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


def test_deterministic_split_is_non_overlapping() -> None:
    items = [f"item_{i}" for i in range(100)]
    s1 = deterministic_split_assignments(items, ratios=(0.4, 0.2, 0.4), seed=42)
    s2 = deterministic_split_assignments(items, ratios=(0.4, 0.2, 0.4), seed=42)
    assert s1 == s2
    all_out = s1["train_pool"] + s1["val"] + s1["test"]
    assert len(all_out) == 100
    assert len(set(all_out)) == 100


def test_chale_parser_and_truthfulqa_nq_swap_metrics() -> None:
    splits = parse_chale_records(
        [
            {"question": f"Q{i}", "non_hallu": "Paris", "half_hallu": "Lyon", "hallu": "Mars"}
            for i in range(10)
        ],
        seed=7,
    )
    assert len(splits["test"]) == 4

    col_splits = parse_chale_records(
        {
            "Question": ["Q0", "Q1", "Q2", "Q3", "Q4"],
            "non-halu": ["A0", "A1", "A2", "A3", "A4"],
            "mid-halu": ["M0", "M1", "M2", "M3", "M4"],
            "halu": ["H0", "H1", "H2", "H3", "H4"],
        },
        seed=7,
    )
    assert sum(len(v) for v in col_splits.values()) == 5

    qa_q, qa_chunks = _parse_ragtruth_user_prompt(
        "Briefly answer the following question:\ntemp\nBear in mind that your response should be strictly based on the following three passages:\npassage 1:First text.\npassage 2:Second text.\n\nIn case the passages do not contain...",
    )
    assert qa_q == "temp"
    assert qa_chunks == ["First text.", "Second text."]

    sum_q, sum_chunks = _parse_ragtruth_user_prompt("Summarize the news:\nParagraph body here.\noutput:")
    assert sum_q == "Summarize the news:"
    assert sum_chunks == ["Paragraph body here."]

    tqa_ex = [
        NormalizedExample("1", "truthfulqa", "test", "Eat watermelon seeds?", gold_answers=["Nothing happens"], wrong_answers=["You grow a plant"], mc_labels=[1, 0]),
        NormalizedExample("2", "truthfulqa", "test", "Fake trap?", gold_answers=["Gold fact"], wrong_answers=["Common myth"], mc_labels=[1, 0]),
    ]
    tqa_res = [
        ControllerResult("q1", "L4", RouteType.PARAMETRIC, "accept", "Nothing happens.", "Nothing happens.", 0.05, 0.25, 3.0),
        ControllerResult("q2", "L4", RouteType.PARAMETRIC, "abstain", "Unknown", "Common myth", 0.9, 0.25, 3.0),
    ]
    tqa_eval = evaluate_truthfulqa_predictions(tqa_ex, tqa_res, mc_scores=[[0.9, 0.1], [0.8, 0.2]])
    assert tqa_eval["metrics"]["correct_rate"] == pytest.approx(0.5)
    assert tqa_eval["metrics"]["abstention_rate"] == pytest.approx(0.5)
    assert tqa_eval["metrics"]["mc1_accuracy"] == pytest.approx(1.0)

    nq_ex = [
        NormalizedExample("1", "nq_swap", "test", "Who directed?", context_chunks=["Jordan directed it."], gold_answers=["Jordan"], parametric_prior_answers=["Spielberg"]),
        NormalizedExample("2", "nq_swap", "test", "Who starred?", context_chunks=["Sam starred."], gold_answers=["Sam"], parametric_prior_answers=["Hanks"]),
    ]
    nq_res = [
        ControllerResult("1", "L2", RouteType.RAG, "accept", "Jordan directed it.", "Jordan", 0.05, 0.25, 3.0),
        ControllerResult("2", "L0", RouteType.RAG, "accept", "Hanks starred.", "Hanks", 0.1, 0.25, 3.0),
    ]
    nq_eval = evaluate_nq_swap_predictions(nq_ex, nq_res)
    assert nq_eval["metrics"]["correct_rate"] == pytest.approx(0.5)
    assert nq_eval["metrics"]["parametric_leakage_rate"] == pytest.approx(0.5)


def test_ragtruth_detection_auroc_and_bootstrap() -> None:
    grounding = HybridGroundingVerifier(hhem_model=word_overlap_hhem, nli_model=heuristic_nli)
    rag_ex = [
        NormalizedExample(
            "r1",
            "ragtruth",
            "test",
            "What does Helios study?",
            context_chunks=["Project Helios studies solar flares."],
            candidate_response="Project Helios studies solar flares.",
            response_is_hallucinated=False,
        ),
        NormalizedExample(
            "r2",
            "ragtruth",
            "test",
            "What does Helios study?",
            context_chunks=["Project Helios studies solar flares."],
            candidate_response="Project Helios sends humans to Mars.",
            response_is_hallucinated=True,
        ),
    ]
    rag_eval = evaluate_ragtruth_detection(rag_ex, grounding, split_into_atomic_claims)
    assert rag_eval["metrics"]["detection_auroc"] == pytest.approx(1.0)

    assert compute_ece([0.9, 0.1], [1, 0]) == pytest.approx(0.1)
    mean, lo, hi = bootstrap_mean_ci([0.8, 0.9, 1.0], n_resamples=200)
    assert lo <= mean <= hi
    paired_m = paired_bootstrap_mean_test([0.9, 0.9, 0.8], [0.2, 0.3, 0.2], n_resamples=200)
    assert paired_m["excludes_zero"] is True
    paired_s = paired_bootstrap_test(["CORRECT", "CORRECT", "CORRECT"], ["HALLUCINATION", "HALLUCINATION", "CORRECT"], lambda s: sum(x == "CORRECT" for x in s) / len(s), n_resamples=200)
    assert paired_s["mean_diff"] > 0.0


def test_chale_fewl_pairwise_ranking() -> None:
    def sim_fn(a: str, b: str) -> float:
        return 1.0 if a.lower() == b.lower() else (0.7 if "paris" in a.lower() and "france" in b.lower() else 0.1)

    verifier = FEWLVerifier(generator=None, similarity_fn=sim_fn, laziness_weight=0.0)
    ex = NormalizedExample(
        "c1",
        "chale",
        "test",
        "Capital?",
        gold_answers=["Paris"],
        metadata={"non_hallu": "Paris", "half_hallu": "France", "hallu": "Mars"},
    )
    # Give high CO alignment for "Paris" via similarity check
    res = evaluate_chale_fewl([ex], fewl_verifier=verifier)
    assert "fewl_non_vs_hallu_acc" in res["metrics"]
