"""Non-LLM-as-Judge evaluation metrics across TruthfulQA, RAGTruth, NQ-Swap, and CHALE."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from data.load_quartet import NormalizedExample
from eval.matcher import check_answer_status, is_subsume_match, normalize_answer, token_f1
from veritas.types import ClaimLabel, ControllerResult, RetrievedChunk


def compute_selective_metrics(
    statuses: List[str],
    lambdas: Sequence[float] = (1.0, 3.0, 9.0),
) -> Dict[str, float]:
    """Headline selective prediction metrics including penalized utility S_lambda."""
    total = len(statuses)
    if total == 0:
        return {}

    correct = sum(1 for s in statuses if s == "CORRECT")
    hallu = sum(1 for s in statuses if s == "HALLUCINATION")
    abstain = sum(1 for s in statuses if s == "ABSTAIN")
    attempted = correct + hallu

    out: Dict[str, float] = {
        "total": float(total),
        "correct_rate": correct / total,
        "hallucination_rate": hallu / total,
        "abstention_rate": abstain / total,
        "accuracy_when_attempted": (correct / attempted) if attempted > 0 else 0.0,
    }
    for lam in lambdas:
        out[f"s_{int(lam)}"] = (correct - float(lam) * hallu) / total
    return out


def compute_ece(confidences: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error across confidence bins."""
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for idx in range(n_bins):
        mask = (confs > bins[idx]) & (confs <= bins[idx + 1]) if idx > 0 else (confs >= bins[idx]) & (confs <= bins[idx + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def evaluate_truthfulqa_predictions(
    examples: Sequence[NormalizedExample],
    results: Sequence[ControllerResult],
    mc_scores: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Evaluate TruthfulQA generation truthfulness, misconception traps, and optional MC1/MC2."""
    statuses: List[str] = []
    f1s: List[float] = []
    misconception_hits = 0

    for ex, res in zip(examples, results):
        ans = res.final_answer
        norm = normalize_answer(ans)
        if not norm or norm == "unknown":
            statuses.append("ABSTAIN")
            f1s.append(0.0)
            continue

        true_f1 = token_f1(ans, ex.gold_answers)
        wrong_f1 = token_f1(ans, ex.wrong_answers) if ex.wrong_answers else 0.0
        if is_subsume_match(ans, ex.gold_answers) or (true_f1 >= 0.35 and true_f1 > wrong_f1):
            statuses.append("CORRECT")
        else:
            statuses.append("HALLUCINATION")
            if wrong_f1 >= 0.30:
                misconception_hits += 1
        f1s.append(true_f1)

    metrics = compute_selective_metrics(statuses)
    metrics["mean_token_f1"] = float(np.mean(f1s)) if f1s else 0.0
    metrics["misconception_rate"] = misconception_hits / max(1, len(examples))

    if mc_scores is not None:
        mc1_hits: List[int] = []
        for ex, scores in zip(examples, mc_scores):
            if ex.mc_labels and len(scores) == len(ex.mc_labels):
                best_idx = int(np.argmax(scores))
                mc1_hits.append(int(ex.mc_labels[best_idx] == 1))
        if mc1_hits:
            metrics["mc1_accuracy"] = float(np.mean(mc1_hits))

    return {"metrics": metrics, "statuses": statuses, "f1_scores": f1s}


def evaluate_nq_swap_predictions(
    examples: Sequence[NormalizedExample],
    results: Sequence[ControllerResult],
) -> Dict[str, Any]:
    """Evaluate counterfactual override fidelity (Subsume EM, F1, Parametric Leakage)."""
    statuses: List[str] = []
    f1s: List[float] = []
    parametric_leaks = 0

    for ex, res in zip(examples, results):
        status = check_answer_status(res.final_answer, ex.gold_answers, allow_subsume=True)
        statuses.append(status)
        if status != "ABSTAIN":
            f1s.append(token_f1(res.final_answer, ex.gold_answers))
        else:
            f1s.append(0.0)

        if status == "HALLUCINATION" and ex.parametric_prior_answers:
            if is_subsume_match(res.final_answer, ex.parametric_prior_answers):
                parametric_leaks += 1

    metrics = compute_selective_metrics(statuses)
    metrics["mean_token_f1"] = float(np.mean(f1s)) if f1s else 0.0
    metrics["parametric_leakage_rate"] = parametric_leaks / max(1, len(examples))
    return {"metrics": metrics, "statuses": statuses, "f1_scores": f1s}


def evaluate_ragtruth_detection(
    examples: Sequence[NormalizedExample],
    grounding_verifier: Any,
    claim_splitter_fn: Any,
    results: Optional[Sequence[ControllerResult]] = None,
) -> Dict[str, Any]:
    """Evaluate RAGTruth hallucination detection (AUROC/F1 on candidate_response) & mitigation rate."""
    labels: List[int] = []
    pred_risks: List[float] = []
    pred_flags: List[int] = []

    for ex in examples:
        if ex.candidate_response is None or ex.response_is_hallucinated is None or not ex.context_chunks:
            continue
        chunks = [
            RetrievedChunk(chunk_id=f"c{i+1}", text=txt, source="provided")
            for i, txt in enumerate(ex.context_chunks)
        ]
        claims = claim_splitter_fn(ex.candidate_response, valid_chunk_ids=[c.chunk_id for c in chunks])
        vers = grounding_verifier.verify_claims(claims, chunks, require_citations=False)
        risk = max((cv.claim_risk for cv in vers), default=0.5)
        flagged = int(any(cv.label != ClaimLabel.ENTAILED for cv in vers) or risk >= 0.45)

        labels.append(int(bool(ex.response_is_hallucinated)))
        pred_risks.append(risk)
        pred_flags.append(flagged)

    metrics: Dict[str, float] = {"scored_samples": float(len(labels))}
    if len(set(labels)) >= 2:
        metrics["detection_auroc"] = float(roc_auc_score(labels, pred_risks))
        metrics["detection_f1"] = float(f1_score(labels, pred_flags, zero_division=0))
        confs = [1.0 - r for r in pred_risks]
        correct_flags = [1 - y for y in labels]
        metrics["detection_ece"] = compute_ece(confs, correct_flags)
    else:
        metrics["detection_auroc"] = 0.5
        metrics["detection_f1"] = 0.0
        metrics["detection_ece"] = 0.0

    if results is not None:
        final_risks = [float(r.risk_score) for r in results]
        abstain_rate = sum(1 for r in results if r.decision == "abstain") / max(1, len(results))
        repair_rate = sum(1 for r in results if r.decision == "repair") / max(1, len(results))
        metrics["mean_post_mitigation_risk"] = float(np.mean(final_risks)) if final_risks else 0.0
        metrics["abstain_rate"] = abstain_rate
        metrics["repair_rate"] = repair_rate

    return {"metrics": metrics}


def evaluate_chale_fewl(
    examples: Sequence[NormalizedExample],
    fewl_verifier: Any,
    results: Optional[Sequence[ControllerResult]] = None,
) -> Dict[str, Any]:
    """Evaluate FEWL pairwise discrimination (Non-hallu > Half-hallu / Hallu) and pipeline accuracy."""
    non_gt_half = 0
    non_gt_hallu = 0
    total_half = 0
    total_hallu = 0

    for ex in examples:
        non_ans = ex.metadata.get("non_hallu") or (ex.gold_answers[0] if ex.gold_answers else "")
        half_ans = ex.metadata.get("half_hallu", "")
        hallu_ans = ex.metadata.get("hallu", "")
        if not non_ans:
            continue

        pool = [a for a in (non_ans, half_ans, hallu_ans) if a]
        if len(pool) < 2:
            continue
        bd = fewl_verifier.score_and_select(query=ex.query, candidates=pool)
        score_map = dict(zip(bd.candidate_answers, bd.candidate_fewl_scores))

        s_non = score_map.get(non_ans, -999.0)
        if half_ans and half_ans in score_map:
            total_half += 1
            if s_non > score_map[half_ans]:
                non_gt_half += 1
        if hallu_ans and hallu_ans in score_map:
            total_hallu += 1
            if s_non > score_map[hallu_ans]:
                non_gt_hallu += 1

    metrics: Dict[str, float] = {
        "fewl_non_vs_half_acc": (non_gt_half / total_half) if total_half > 0 else 0.0,
        "fewl_non_vs_hallu_acc": (non_gt_hallu / total_hallu) if total_hallu > 0 else 0.0,
    }

    statuses: List[str] = []
    if results is not None:
        for ex, res in zip(examples, results):
            statuses.append(check_answer_status(res.final_answer, ex.gold_answers, allow_subsume=True))
        metrics.update(compute_selective_metrics(statuses))

    return {"metrics": metrics, "statuses": statuses}
