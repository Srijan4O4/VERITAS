"""Validation-only calibration for VERITAS thresholds (RAG NLI weights & FEWL cutoff).

Never fits on test splits or synthetic data. Writes configs/calibrated_thresholds.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

from data.load_quartet import load_quartet_datasets
from veritas.config import load_config
from veritas.generation.llm_engine import LocalInstructEngine
from veritas.retrieval.retriever import RelevanceGatedRetriever
from veritas.types import RetrievedChunk
from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.fewl_verifier import FEWLCache, FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


def calibrate_on_validation(cfg: Dict[str, Any], val_limit: int = 100) -> Dict[str, Any]:
    """Fit RAG risk weights on RAGTruth val and FEWL decision threshold on CHALE val."""
    import torch

    bundle = load_quartet_datasets(
        cfg,
        datasets_to_load=["ragtruth", "chale"],
        limit_per_split=val_limit,
    )

    ver_cfg = cfg.get("verification", {})
    default_prior = {"hhem_risk": 0.45, "contradiction": 0.40, "uncited_penalty": 0.15}
    temp_device = "cuda" if torch.cuda.is_available() else ver_cfg.get("device", "cpu")
    gpu_grounding = HybridGroundingVerifier(
        hhem_model_name=ver_cfg.get("hhem_model", "vectara/hallucination_evaluation_model"),
        nli_model_name=ver_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-small"),
        device=temp_device,
        risk_weights=default_prior,
    )

    # 1. Calibrate RAG risk weights using real RAGTruth validation responses on GPU before LLM load.
    rag_features: List[List[float]] = []
    rag_labels: List[int] = []
    for ex in bundle["ragtruth"]["val"]:
        if ex.candidate_response is None or ex.response_is_hallucinated is None or not ex.context_chunks:
            continue
        chunks = [RetrievedChunk(chunk_id=f"c{i+1}", text=t) for i, t in enumerate(ex.context_chunks)]
        claims = split_into_atomic_claims(ex.candidate_response, valid_chunk_ids=[c.chunk_id for c in chunks])
        vers = gpu_grounding.verify_claims(claims, chunks, require_citations=False)
        if not vers:
            continue
        worst_h = max(1.0 - cv.hhem_score for cv in vers)
        worst_c = max(cv.contradiction_prob for cv in vers)
        rag_features.append([worst_h, worst_c])
        rag_labels.append(int(bool(ex.response_is_hallucinated)))

    calibrated_weights = dict(default_prior)
    if len(set(rag_labels)) >= 2 and len(rag_features) >= 20:
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=500, random_state=42)
        clf.fit(np.asarray(rag_features), np.asarray(rag_labels))
        # Preserve orthogonal detector diversity via minimum floor before scaling to 0.85.
        raw_coef = np.maximum(0.25, clf.coef_[0])
        norm_w = raw_coef / float(np.sum(raw_coef))
        calibrated_weights = {
            "hhem_risk": float(0.85 * norm_w[0]),
            "contradiction": float(0.85 * norm_w[1]),
            "uncited_penalty": 0.15,
        }

    del gpu_grounding
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    grounding = HybridGroundingVerifier.from_config(cfg)

    # 2. Calibrate FEWL parametric threshold using CHALE validation pairs.
    fewl_cfg = cfg.get("fewl", {})
    ret_cfg = cfg.get("retrieval", {})
    retriever = RelevanceGatedRetriever.from_corpus_file(cfg.get("retrieval", {}).get("corpus_path"), cfg)
    cache = FEWLCache.load(fewl_cfg.get("cache_dir", "data/fewl_cache"))
    generator = LocalInstructEngine.from_config(cfg)
    fewl_verifier = FEWLVerifier(
        generator=generator,
        similarity_fn=grounding.score_hhem,
        batch_similarity_fn=grounding.score_hhem_batch,
        embed_fn=retriever.encode_texts,
        cache=cache,
        iw_co_k=int(fewl_cfg.get("iw_co_k", 4)),
        knn_k=int(fewl_cfg.get("knn_k", 5)),
        knn_max_sim=float(fewl_cfg.get("knn_max_sim", 0.85)),
        laziness_weight=float(fewl_cfg.get("laziness_weight", 0.5)),
    )

    fewl_scores: List[float] = []
    fewl_bad_labels: List[int] = []
    for ex in bundle["chale"]["val"][:60]:
        non_a = ex.metadata.get("non_hallu", "")
        bad_a = ex.metadata.get("hallu") or ex.metadata.get("half_hallu") or ""
        if not non_a or not bad_a:
            continue
        bd = fewl_verifier.score_and_select(ex.query, [non_a, bad_a])
        fewl_scores.extend(bd.candidate_fewl_scores[:2])
        fewl_bad_labels.extend([0, 1])

    cache.save(fewl_cfg.get("cache_dir", "data/fewl_cache"))

    score_threshold = float(fewl_cfg.get("score_threshold", 0.17))
    risk_slope = float(fewl_cfg.get("risk_slope", 25.0))
    if len(set(fewl_bad_labels)) >= 2 and fewl_scores:
        # Un-shrunk logistic fit (C=100.0) over narrow FEWL range with slope floored >= 15.0
        # so clear consensus candidates stay confidently below lambda=3 threshold (0.25).
        lr = LogisticRegression(class_weight="balanced", C=100.0, max_iter=500, random_state=42)
        lr.fit(np.asarray(fewl_scores).reshape(-1, 1), np.asarray(fewl_bad_labels))
        coef = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])
        if coef < -1e-4:
            risk_slope = float(np.clip(-coef, 15.0, 35.0))
            score_threshold = float(np.clip(intercept / (-coef), 0.10, 0.24))

    calib_payload = {
        "verification": {"rag_risk_weights": calibrated_weights},
        "fewl": {"score_threshold": score_threshold, "risk_slope": risk_slope},
    }
    out_path = Path(cfg.get("system", {}).get("calibration_file", "configs/calibrated_thresholds.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(calib_payload, handle, indent=2)
    print(f"Saved calibrated validation thresholds to {out_path}.")
    return calib_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate VERITAS thresholds strictly on validation splits.")
    parser.add_argument("--config", type=str, default="configs/veritas_config.yaml")
    parser.add_argument("--val-limit", type=int, default=100)
    args = parser.parse_args()
    cfg = load_config(args.config)
    calibrate_on_validation(cfg, val_limit=args.val_limit)


if __name__ == "__main__":
    main()
