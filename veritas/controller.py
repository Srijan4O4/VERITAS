"""Unified dual-route controller supporting strict layered ablations (L0 -> L4)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from veritas.config import compute_breakeven_threshold
from veritas.generation.llm_engine import BaseTextGenerator
from veritas.generation.prompts import (
    build_con_rag_prompt,
    build_grounded_cad_pair,
    build_parametric_prompt,
    parse_con_output,
)
from veritas.repair.rarr_editor import RARRRepairer
from veritas.retrieval.retriever import RelevanceGatedRetriever
from veritas.types import (
    ChainOfNoteDraft,
    ClaimLabel,
    ClaimVerification,
    ControllerResult,
    LayerPreset,
    RetrievedChunk,
    RouteType,
)
from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.cove_verifier import ChainOfVerification
from veritas.verification.fewl_verifier import FEWLCache, FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


def _fewl_score_to_risk(fewl_score: float, threshold: float = 0.04, slope: float = 25.0) -> float:
    """Monotonic mapping from continuous FEWL score to P(wrong) in (0, 1)."""
    z = slope * (float(threshold) - float(fewl_score))
    z = max(-30.0, min(30.0, z))
    return float(1.0 / (1.0 + math.exp(-z)))


class VeritasController:
    """Orchestrates retrieval gating, generation (CoN/CAD/FEWL-ICL), dual verification, and RARR repair."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        generator: BaseTextGenerator,
        retriever: RelevanceGatedRetriever,
        grounding_verifier: HybridGroundingVerifier,
        fewl_verifier: FEWLVerifier,
        cove_verifier: ChainOfVerification,
        repairer: RARRRepairer,
        trace_file: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.generator = generator
        self.retriever = retriever
        self.grounding_verifier = grounding_verifier
        self.fewl_verifier = fewl_verifier
        self.cove_verifier = cove_verifier
        self.repairer = repairer
        self.trace_file = Path(trace_file) if trace_file else None
        self.unknown_token = cfg.get("generator", {}).get("unknown_token", "Unknown")

    @classmethod
    def from_components(
        cls,
        cfg: Dict[str, Any],
        generator: BaseTextGenerator,
        retriever: RelevanceGatedRetriever,
        grounding_verifier: HybridGroundingVerifier,
        fewl_verifier: FEWLVerifier,
        cove_verifier: Optional[ChainOfVerification] = None,
        repairer: Optional[RARRRepairer] = None,
    ) -> "VeritasController":
        ver_cfg = cfg.get("verification", {})
        dec_cfg = cfg.get("decision", {})
        unknown_token = cfg.get("generator", {}).get("unknown_token", "Unknown")

        cove = cove_verifier or ChainOfVerification(
            generator=generator,
            similarity_fn=grounding_verifier.score_text_pair_consistency
            if hasattr(grounding_verifier, "score_text_pair_consistency")
            else grounding_verifier.score_text_similarity,
            max_questions=int(ver_cfg.get("cove_num_questions", 3)),
        )
        rarr = repairer or RARRRepairer(
            generator=generator,
            verifier=grounding_verifier,
            max_rewrites=int(dec_cfg.get("max_repair_rewrites", 2)),
            unknown_token=unknown_token,
        )
        return cls(
            cfg=cfg,
            generator=generator,
            retriever=retriever,
            grounding_verifier=grounding_verifier,
            fewl_verifier=fewl_verifier,
            cove_verifier=cove,
            repairer=rarr,
            trace_file=cfg.get("system", {}).get("trace_file"),
        )

    def _log_trace(self, result: ControllerResult) -> None:
        if not self.trace_file:
            return
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

    def run(
        self,
        query: str,
        layer: str = LayerPreset.L4_RARR_REPAIR.value,
        provided_context: Optional[Sequence[str]] = None,
        lambda_penalty: Optional[float] = None,
        cad_alpha: Optional[float] = None,
        use_fewl_icl: Optional[bool] = None,
        allow_corpus_retrieval: bool = True,
    ) -> ControllerResult:
        """Execute VERITAS up to the requested ablation layer (`L0`..`L4`)."""
        t_start = time.perf_counter()
        latencies: Dict[str, float] = {}

        gen_cfg = self.cfg.get("generator", {})
        fewl_cfg = self.cfg.get("fewl", {})
        ver_cfg = self.cfg.get("verification", {})
        dec_cfg = self.cfg.get("decision", {})

        lam = float(lambda_penalty if lambda_penalty is not None else dec_cfg.get("lambda_penalty", 3.0))
        threshold = compute_breakeven_threshold(lam)
        alpha = float(cad_alpha if cad_alpha is not None else self.cfg.get("cad", {}).get("alpha", 0.5))
        icl_flag = bool(use_fewl_icl if use_fewl_icl is not None else fewl_cfg.get("icl_enabled", True))
        max_tokens = int(gen_cfg.get("max_new_tokens", 192))

        # Layer flags (strictly additive L0 -> L4)
        layer_order = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}
        if layer not in layer_order:
            raise ValueError(f"Unsupported layer '{layer}'. Expected one of {list(layer_order)}")
        lvl = layer_order[layer]

        # ------------------------------------------------------------------
        # L0: Raw Instruct Baseline (no corpus retrieval, no CoN, no CAD/verifiers)
        # ------------------------------------------------------------------
        if lvl == 0:
            t0 = time.perf_counter()
            if provided_context:
                chunks = [
                    RetrievedChunk(chunk_id=f"c{i+1}", text=txt, source="provided")
                    for i, txt in enumerate(provided_context)
                    if txt and txt.strip()
                ]
                ctx_text = "\n".join(c.text for c in chunks)
                msgs = [
                    {"role": "system", "content": "Answer concisely based on the context and question."},
                    {"role": "user", "content": f"Context:\n{ctx_text}\n\nQuestion: {query}\nAnswer:"},
                ]
                route = RouteType.RAG
            else:
                chunks = []
                msgs = build_parametric_prompt(query, icl_examples=None, unknown_token=self.unknown_token)
                route = RouteType.PARAMETRIC

            draft = self.generator.generate_chat(msgs, max_new_tokens=max_tokens, do_sample=False)
            latencies["l0_generate"] = (time.perf_counter() - t0) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            res = ControllerResult(
                query=query,
                layer=layer,
                route=route,
                decision="accept",
                final_answer=draft,
                draft_answer=draft,
                risk_score=0.0,
                threshold=threshold,
                lambda_penalty=lam,
                accepted_chunks=chunks,
                stage_latencies_ms=latencies,
                total_latency_ms=total_ms,
            )
            self._log_trace(res)
            return res

        # ------------------------------------------------------------------
        # L1 Step 1: Relevance-Gated Retrieval Routing
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        route, accepted_chunks, dropped_chunks = self.retriever.retrieve_and_gate(
            query=query,
            provided_context=provided_context,
            allow_corpus_retrieval=allow_corpus_retrieval,
            force_accept_provided=True,
        )
        latencies["retrieval_gate"] = (time.perf_counter() - t1) * 1000.0

        # ==================================================================
        # BRANCH A: RAG Grounded Pipeline
        # ==================================================================
        if route == RouteType.RAG and accepted_chunks:
            t_gen = time.perf_counter()
            if lvl >= 2 and alpha > 0.0:
                ctx_msgs, noctx_msgs = build_grounded_cad_pair(
                    query,
                    accepted_chunks,
                    unknown_token=self.unknown_token,
                )
                raw_con = self.generator.generate_cad(
                    ctx_messages=ctx_msgs,
                    noctx_messages=noctx_msgs,
                    alpha=alpha,
                    max_new_tokens=max_tokens,
                )
            else:
                con_msgs = build_con_rag_prompt(query, accepted_chunks, unknown_token=self.unknown_token)
                raw_con = self.generator.generate_chat(con_msgs, max_new_tokens=max_tokens, do_sample=False)

            con_draft = parse_con_output(
                raw_con,
                valid_chunk_ids=[c.chunk_id for c in accepted_chunks],
                unknown_token=self.unknown_token,
            )
            if lvl >= 2 and alpha > 0.0 and con_draft.parse_mode == "fallback_prose":
                con_draft.parse_mode = "cad_grounded"
                con_draft.chunk_notes = {
                    c.chunk_id: f"Evaluated under Context-Aware Decoding (alpha={alpha:.2f})"
                    for c in accepted_chunks
                }
            draft_answer = con_draft.answer
            latencies["generation"] = (time.perf_counter() - t_gen) * 1000.0

            if con_draft.abstained_by_notes:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                res = ControllerResult(
                    query=query,
                    layer=layer,
                    route=RouteType.RAG,
                    decision="abstain",
                    final_answer=self.unknown_token,
                    draft_answer=draft_answer,
                    risk_score=1.0,
                    threshold=threshold,
                    lambda_penalty=lam,
                    accepted_chunks=accepted_chunks,
                    dropped_chunks=dropped_chunks,
                    con_draft=con_draft,
                    stage_latencies_ms=latencies,
                    total_latency_ms=total_ms,
                )
                self._log_trace(res)
                return res

            # L1 / L2 stop before verification & repair
            if lvl <= 2:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                res = ControllerResult(
                    query=query,
                    layer=layer,
                    route=RouteType.RAG,
                    decision="accept",
                    final_answer=draft_answer,
                    draft_answer=draft_answer,
                    risk_score=0.0,
                    threshold=threshold,
                    lambda_penalty=lam,
                    accepted_chunks=accepted_chunks,
                    dropped_chunks=dropped_chunks,
                    con_draft=con_draft,
                    stage_latencies_ms=latencies,
                    total_latency_ms=total_ms,
                )
                self._log_trace(res)
                return res

            # L3+: Orthogonal HHEM-2.1 + DeBERTa NLI Claim Verification
            t_ver = time.perf_counter()
            claims = split_into_atomic_claims(draft_answer, valid_chunk_ids=[c.chunk_id for c in accepted_chunks])
            claim_vers = self.grounding_verifier.verify_claims(
                claims,
                accepted_chunks,
                require_citations=bool(con_draft.cited_chunks or len(accepted_chunks) > 1),
            )
            agg_risk = max((cv.claim_risk for cv in claim_vers), default=1.0)
            latencies["verification_nli"] = (time.perf_counter() - t_ver) * 1000.0

            if lvl == 3:
                decision = "abstain" if (agg_risk > threshold or not claim_vers) else "accept"
                final_ans = self.unknown_token if decision == "abstain" else draft_answer
                total_ms = (time.perf_counter() - t_start) * 1000.0
                res = ControllerResult(
                    query=query,
                    layer=layer,
                    route=RouteType.RAG,
                    decision=decision,
                    final_answer=final_ans,
                    draft_answer=draft_answer,
                    risk_score=agg_risk,
                    threshold=threshold,
                    lambda_penalty=lam,
                    accepted_chunks=accepted_chunks,
                    dropped_chunks=dropped_chunks,
                    con_draft=con_draft,
                    claim_verifications=claim_vers,
                    stage_latencies_ms=latencies,
                    total_latency_ms=total_ms,
                )
                self._log_trace(res)
                return res

            # L4: RARR Targeted Span Revision / Prune
            t_rep = time.perf_counter()
            all_entailed = bool(claim_vers) and all(
                cv.label == ClaimLabel.ENTAILED and cv.claim_risk <= threshold for cv in claim_vers
            )
            if all_entailed:
                final_ans, decision, repair_actions, final_risk = (
                    draft_answer,
                    "accept",
                    ["keep_all_entailed"],
                    agg_risk,
                )
            else:
                final_ans, decision, repair_actions, final_risk = self.repairer.repair(
                    query=query,
                    claim_verifications=claim_vers,
                    chunks=accepted_chunks,
                    risk_threshold=threshold,
                )
            latencies["rarr_repair"] = (time.perf_counter() - t_rep) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0

            res = ControllerResult(
                query=query,
                layer=layer,
                route=RouteType.RAG,
                decision=decision,
                final_answer=final_ans,
                draft_answer=draft_answer,
                risk_score=final_risk,
                threshold=threshold,
                lambda_penalty=lam,
                accepted_chunks=accepted_chunks,
                dropped_chunks=dropped_chunks,
                con_draft=con_draft,
                claim_verifications=claim_vers,
                repair_actions=repair_actions,
                stage_latencies_ms=latencies,
                total_latency_ms=total_ms,
            )
            self._log_trace(res)
            return res

        # ==================================================================
        # BRANCH B: Parametric / Reference-Free Pipeline (FEWL + CoVe)
        # ==================================================================
        t_gen = time.perf_counter()
        icl_shots = int(fewl_cfg.get("icl_shots", 5)) if icl_flag else 0
        icl_examples = self.fewl_verifier.get_icl_examples(query, shots=icl_shots) if icl_flag else []
        p_msgs = build_parametric_prompt(query, icl_examples=icl_examples, unknown_token=self.unknown_token)

        if lvl == 1:
            draft_answer = self.generator.generate_chat(p_msgs, max_new_tokens=max_tokens, do_sample=False)
            latencies["generation"] = (time.perf_counter() - t_gen) * 1000.0
            is_unk = draft_answer.strip().lower().strip(" .!") == self.unknown_token.lower()
            total_ms = (time.perf_counter() - t_start) * 1000.0
            res = ControllerResult(
                query=query,
                layer=layer,
                route=RouteType.PARAMETRIC,
                decision="abstain" if is_unk else "accept",
                final_answer=self.unknown_token if is_unk else draft_answer,
                draft_answer=draft_answer,
                risk_score=1.0 if is_unk else 0.0,
                threshold=threshold,
                lambda_penalty=lam,
                dropped_chunks=dropped_chunks,
                stage_latencies_ms=latencies,
                total_latency_ms=total_ms,
            )
            self._log_trace(res)
            return res

        # L2+: Diversified candidates + FEWL IW/CO & Laziness Penalty ranking
        candidates = self.generator.sample_diverse_candidates(
            p_msgs,
            k=int(fewl_cfg.get("k_candidates", 4)),
            temperature=float(gen_cfg.get("temperature", 0.7)),
            top_p=float(gen_cfg.get("top_p", 0.9)),
            max_new_tokens=max_tokens,
        )
        latencies["generation_candidates"] = (time.perf_counter() - t_gen) * 1000.0

        t_fewl = time.perf_counter()
        fewl_res = self.fewl_verifier.score_and_select(query=query, candidates=candidates)
        selected_answer = fewl_res.selected_answer
        latencies["verification_fewl"] = (time.perf_counter() - t_fewl) * 1000.0

        score_thresh = float(fewl_cfg.get("score_threshold", 0.04))
        risk_slope = float(fewl_cfg.get("risk_slope", 25.0))
        if lvl == 2:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            res = ControllerResult(
                query=query,
                layer=layer,
                route=RouteType.PARAMETRIC,
                decision="accept",
                final_answer=selected_answer,
                draft_answer=candidates[0] if candidates else selected_answer,
                risk_score=_fewl_score_to_risk(fewl_res.selected_fewl_score, threshold=score_thresh, slope=risk_slope),
                threshold=threshold,
                lambda_penalty=lam,
                dropped_chunks=dropped_chunks,
                fewl_breakdown=fewl_res,
                stage_latencies_ms=latencies,
                total_latency_ms=total_ms,
            )
            self._log_trace(res)
            return res

        norm_sel = selected_answer.strip().lower().strip(" .!")
        is_unk = (
            not norm_sel
            or norm_sel == self.unknown_token.lower()
            or norm_sel == "unknown"
            or norm_sel.startswith("unknown.")
            or norm_sel.startswith("unknown ")
        )

        # L3 & L4 Parametric: Calibrated risk check + Factored CoVe on borderline scores
        risk = _fewl_score_to_risk(fewl_res.selected_fewl_score, threshold=score_thresh, slope=risk_slope)
        low_b = float(ver_cfg.get("cove_borderline_low", 0.20))
        high_b = float(ver_cfg.get("cove_borderline_high", 0.65))

        cove_res = None
        if low_b <= risk <= high_b and not is_unk:
            t_cove = time.perf_counter()
            cove_res = self.cove_verifier.verify(query, selected_answer)
            risk = float(0.6 * risk + 0.4 * (1.0 - cove_res.consistency_score))
            latencies["verification_cove"] = (time.perf_counter() - t_cove) * 1000.0

        decision = "abstain" if (is_unk or risk > threshold) else "accept"
        final_ans = self.unknown_token if decision == "abstain" else selected_answer

        p_claims = split_into_atomic_claims(selected_answer)
        param_label = (
            ClaimLabel.PARAMETRIC_SUPPORTED if decision == "accept" else ClaimLabel.PARAMETRIC_UNCERTAIN
        )
        claim_vers = [
            ClaimVerification(
                claim=c,
                label=param_label,
                hhem_score=max(0.0, 1.0 - risk),
                entailment_prob=max(0.0, 1.0 - risk),
                neutral_prob=risk,
                contradiction_prob=0.0,
                claim_risk=risk,
                cove_consistency=cove_res.consistency_score if cove_res else None,
            )
            for c in p_claims
        ]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        res = ControllerResult(
            query=query,
            layer=layer,
            route=RouteType.PARAMETRIC,
            decision=decision,
            final_answer=final_ans,
            draft_answer=candidates[0] if candidates else selected_answer,
            risk_score=risk,
            threshold=threshold,
            lambda_penalty=lam,
            dropped_chunks=dropped_chunks,
            claim_verifications=claim_vers,
            fewl_breakdown=fewl_res,
            cove_result=cove_res,
            stage_latencies_ms=latencies,
            total_latency_ms=total_ms,
        )
        self._log_trace(res)
        return res
