"""Tests for Relevance Gate routing (fixing noisy-retrieval poisoning) and CoN JSON parsing."""

import pytest

from eval.matcher import normalize_answer
from stubs import StubDenseModel, StubReranker
from veritas.generation.prompts import parse_con_output
from veritas.retrieval.retriever import RelevanceGatedRetriever, audit_retrieval_recall
from veritas.types import RouteType


def test_relevance_gate_drops_irrelevant_docs_for_general_query() -> None:
    passages = [
        {"title": "The Third Gate", "text": "The Third Gate is a fictional novel written in 2012."},
        {"title": "Drowning Pool", "text": "Drowning Pool is an American rock band formed in Dallas."},
    ]
    retriever = RelevanceGatedRetriever(
        corpus_passages=passages,
        dense_model=StubDenseModel(),
        reranker_model=StubReranker(),
        tau_rel=0.45,
    )
    route, accepted, dropped = retriever.retrieve_and_gate("what is the 3rd letter in alphabet?")
    assert route == RouteType.PARAMETRIC
    assert accepted == []
    assert len(dropped) >= 1


def test_relevance_gate_accepts_relevant_passage_with_tags() -> None:
    passages = [
        {"title": "Holes", "text": "The movie Holes had producer Mike Medavoy."},
        {"title": "Other", "text": "Unrelated astronomy entry about nebulae."},
    ]
    retriever = RelevanceGatedRetriever(
        corpus_passages=passages,
        dense_model=StubDenseModel(),
        reranker_model=StubReranker(),
        tau_rel=0.45,
    )
    route, accepted, _ = retriever.retrieve_and_gate("Who was producer of Holes movie?")
    assert route == RouteType.RAG
    assert len(accepted) == 1
    assert accepted[0].chunk_id == "c1"

    audit = audit_retrieval_recall(
        [("Who was producer of Holes movie?", ["Mike Medavoy"])],
        retriever,
        normalize_answer,
    )
    assert audit["recall_at_k"] == pytest.approx(1.0)


def test_parse_con_output_json_and_abstention_fallbacks() -> None:
    fenced = '```json\n{"chunk_notes": {"c1": "Supports Mike Medavoy."}, "answer": "Mike Medavoy [c1].", "cited_chunks": ["c1"]}\n```'
    parsed = parse_con_output(fenced, valid_chunk_ids=["c1", "c2"])
    assert parsed.parse_mode == "json"
    assert parsed.abstained_by_notes is False
    assert parsed.cited_chunks == ["c1"]

    abstain_json = '{"chunk_notes": {"c1": "Irrelevant."}, "answer": "Unknown", "cited_chunks": []}'
    parsed_abs = parse_con_output(abstain_json, valid_chunk_ids=["c1"])
    assert parsed_abs.abstained_by_notes is True
    assert parsed_abs.answer == "Unknown"

    prose = "Mike Medavoy produced it [c1]."
    parsed_prose = parse_con_output(prose, valid_chunk_ids=["c1"])
    assert parsed_prose.parse_mode == "fallback_prose"
    assert parsed_prose.cited_chunks == ["c1"]
