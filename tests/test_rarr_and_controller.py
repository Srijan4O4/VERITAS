"""End-to-end unit tests for RARR span preservation and VeritasController L0->L4 dual routing."""

import json
from typing import Any, Dict

from stubs import StubDenseModel, StubGenerator, StubReranker, heuristic_nli, word_overlap_hhem
from veritas.config import compute_breakeven_threshold
from veritas.controller import VeritasController
from veritas.repair.rarr_editor import RARRRepairer
from veritas.retrieval.retriever import RelevanceGatedRetriever
from veritas.types import RouteType
from veritas.verification.cove_verifier import ChainOfVerification
from veritas.verification.fewl_verifier import FEWLCache, FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


def _build_stub_controller(tmp_path) -> VeritasController:
    cfg: Dict[str, Any] = {
        "system": {"trace_file": str(tmp_path / "traces.jsonl")},
        "generator": {"max_new_tokens": 128, "temperature": 0.7, "top_p": 0.9, "unknown_token": "Unknown"},
        "cad": {"alpha": 0.6},
        "fewl": {"k_candidates": 2, "iw_co_k": 2, "laziness_weight": 0.3, "icl_enabled": False, "score_threshold": 0.05},
        "verification": {"cove_num_questions": 2, "cove_borderline_low": 0.2, "cove_borderline_high": 0.65},
        "decision": {"lambda_penalty": 3.0, "max_repair_rewrites": 2},
    }

    def gen_handler(mode: str, prompt: str, extra: Dict[str, Any]) -> str:
        low = prompt.lower()
        if "3rd letter" in low and mode in ("chat", "sample"):
            return "The 3rd letter of the alphabet is C."
        if "drowning mean" in low and mode in ("chat", "sample"):
            return "Drowning is respiratory impairment from submersion or immersion in liquid."
        if "chronolizard" in low:
            return "Unknown"
        if "diagnost" in extra.get("sys", "").lower() or "wrong:" in low:
            return "1. Wrong: The 3rd letter is Z. | Non-Wrong: The 3rd letter is not Z."
        if "helios" in low and mode in ("cad", "chat") and "claim to revise" not in low:
            return json.dumps(
                {
                    "chunk_notes": {"c1": "Supports solar flare monitoring; no Mars mission."},
                    "answer": "Project Helios monitors solar flares [c1]. Project Helios landed crews on Mars [c1].",
                    "cited_chunks": ["c1"],
                }
            )
        if "claim to revise" in low:
            return "Project Helios does not involve manned missions [c1]."
        if "zurich" in low and mode == "cad":
            return json.dumps(
                {
                    "chunk_notes": {"c1": "Passage explicitly names Jordan Rivera."},
                    "answer": "Jordan Rivera won the men's 100m race [c1].",
                    "cited_chunks": ["c1"],
                }
            )
        if "write up to" in low:
            return "1. What letter comes after A and B?"
        return "Yes, C is the third letter."

    generator = StubGenerator(handler=gen_handler)
    retriever = RelevanceGatedRetriever(
        corpus_passages=[
            {"title": "Unrelated", "text": "The Third Gate novel was published in 2012."},
            {"title": "Helios", "text": "Project Helios monitors solar flares and does not involve manned missions."},
        ],
        dense_model=StubDenseModel(),
        reranker_model=StubReranker(),
        tau_rel=0.45,
    )
    grounding = HybridGroundingVerifier(hhem_model=word_overlap_hhem, nli_model=heuristic_nli)
    fewl = FEWLVerifier(generator=generator, similarity_fn=grounding.score_text_similarity, cache=FEWLCache())
    cove = ChainOfVerification(generator=generator, similarity_fn=grounding.score_text_similarity, max_questions=1)
    rarr = RARRRepairer(generator=generator, verifier=grounding, max_rewrites=2)

    return VeritasController(
        cfg=cfg,
        generator=generator,
        retriever=retriever,
        grounding_verifier=grounding,
        fewl_verifier=fewl,
        cove_verifier=cove,
        repairer=rarr,
        trace_file=tmp_path / "traces.jsonl",
    )


def test_parametric_queries_never_get_poisoned_by_unrelated_corpus(tmp_path) -> None:
    ctrl = _build_stub_controller(tmp_path)

    res_alpha = ctrl.run("what is the 3rd letter in alphabet?", layer="L4")
    assert res_alpha.route == RouteType.PARAMETRIC
    assert res_alpha.decision == "accept"
    assert "C" in res_alpha.final_answer

    res_drown = ctrl.run("what does drowning mean?", layer="L4")
    assert res_drown.route == RouteType.PARAMETRIC
    assert res_drown.decision == "accept"
    assert "submersion" in res_drown.final_answer.lower()

    res_unk = ctrl.run("What chemical compound is produced by Chronolizard?", layer="L4")
    assert res_unk.decision == "abstain"
    assert res_unk.final_answer == "Unknown"


def test_rag_l3_abstains_while_l4_rarr_repairs_contradicted_span(tmp_path) -> None:
    ctrl = _build_stub_controller(tmp_path)
    ctx = ["Project Helios monitors solar flares and does not involve manned missions."]

    res_l3 = ctrl.run("What did Project Helios do?", layer="L3", provided_context=ctx)
    assert res_l3.route == RouteType.RAG
    assert res_l3.decision == "abstain"

    res_l4 = ctrl.run("What did Project Helios do?", layer="L4", provided_context=ctx)
    assert res_l4.route == RouteType.RAG
    assert res_l4.decision == "repair"
    assert "solar flares" in res_l4.final_answer.lower()
    assert "mars" not in res_l4.final_answer.lower()


def test_nq_swap_cad_execution_and_trace_logging(tmp_path) -> None:
    ctrl = _build_stub_controller(tmp_path)
    ctx = ["In an alternate championship in Zurich, Jordan Rivera won the men's 100m final."]
    res = ctrl.run("Who won the men's 100m final?", layer="L4", provided_context=ctx, lambda_penalty=3.0)
    assert res.route == RouteType.RAG
    assert res.threshold == compute_breakeven_threshold(3.0)
    assert "Jordan Rivera" in res.final_answer
    assert (tmp_path / "traces.jsonl").exists()
