"""Interactive Gradio comparison UI with per-claim NLI heatmaps, CoN notes, and FEWL diagnostics."""

from __future__ import annotations

import argparse
import html
import json
import re
from typing import Any, Dict, Optional, Tuple

import gradio as gr

from veritas.config import load_config
from veritas.controller import VeritasController
from veritas.generation.llm_engine import LocalInstructEngine
from veritas.retrieval.retriever import RelevanceGatedRetriever
from veritas.types import ClaimLabel, ControllerResult, RouteType
from veritas.verification.fewl_verifier import FEWLCache, FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


_LABEL_STYLE = {
    ClaimLabel.ENTAILED: ("#155724", "#d4edda", "ENTAILED"),
    ClaimLabel.NEUTRAL: ("#856404", "#fff3cd", "NEUTRAL / UNVERIFIED"),
    ClaimLabel.CONTRADICTED: ("#721c24", "#f8d7da", "CONTRADICTED"),
    ClaimLabel.PARAMETRIC_SUPPORTED: ("#0c5460", "#d1ecf1", "PARAMETRIC SUPPORTED"),
    ClaimLabel.PARAMETRIC_UNCERTAIN: ("#856404", "#fff3cd", "PARAMETRIC UNCERTAIN"),
}


def build_runtime_controller(cfg: Dict[str, Any]) -> VeritasController:
    """Initialize local 4-bit Qwen2.5-3B-Instruct, CPU retrieval, HHEM/NLI, FEWL cache, and controller."""
    ret_cfg = cfg.get("retrieval", {})
    fewl_cfg = cfg.get("fewl", {})

    generator = LocalInstructEngine.from_config(cfg)
    retriever = RelevanceGatedRetriever.from_corpus_file(ret_cfg.get("corpus_path"), cfg)
    grounding = HybridGroundingVerifier.from_config(cfg)
    cache = FEWLCache.load(fewl_cfg.get("cache_dir", "data/fewl_cache"))
    fewl_verifier = FEWLVerifier(
        generator=generator,
        similarity_fn=grounding.score_hhem,
        batch_similarity_fn=grounding.score_hhem_batch,
        embed_fn=retriever.encode_texts,
        cache=cache,
        iw_co_k=int(fewl_cfg.get("iw_co_k", 6)),
        knn_k=int(fewl_cfg.get("knn_k", 5)),
        knn_max_sim=float(fewl_cfg.get("knn_max_sim", 0.85)),
        laziness_weight=float(fewl_cfg.get("laziness_weight", 0.5)),
    )
    return VeritasController.from_components(
        cfg=cfg,
        generator=generator,
        retriever=retriever,
        grounding_verifier=grounding,
        fewl_verifier=fewl_verifier,
    )


def format_diagnostics_html(res: ControllerResult) -> str:
    """Render claim-level entailment heatmap, CoN notes, FEWL scores, and latency profile."""
    route_badge = (
        "<span style='background:#004085;color:#fff;padding:3px 8px;border-radius:4px;font-weight:bold;'>RAG GROUNDED</span>"
        if res.route == RouteType.RAG
        else "<span style='background:#5a32a3;color:#fff;padding:3px 8px;border-radius:4px;font-weight:bold;'>PARAMETRIC + FEWL</span>"
    )
    dec_color = "#28a745" if res.decision == "accept" else ("#d39e00" if res.decision == "repair" else "#dc3545")

    parts = [
        "<div style='font-family:Segoe UI,Roboto,sans-serif;font-size:14px;line-height:1.5;'>",
        f"<div style='padding:12px;background:#f8f9fa;border-left:5px solid {dec_color};border-radius:6px;margin-bottom:12px;'>",
        f"<p style='margin:0 0 6px 0;'>{route_badge} &nbsp; <b>Layer:</b> {html.escape(res.layer)} &nbsp; "
        f"<b>Decision:</b> <span style='color:{dec_color};font-weight:bold;text-transform:uppercase;'>{html.escape(res.decision)}</span> "
        f"(Risk: <code>{res.risk_score:.3f}</code> vs Threshold: <code>{res.threshold:.3f}</code>)</p>",
        f"<p style='margin:0;'><b>Final Output:</b> {html.escape(res.final_answer)}</p>",
        "</div>",
    ]

    if res.claim_verifications:
        parts.append("<h4>Per-Claim Verification Heatmap</h4>")
        for cv in res.claim_verifications:
            fg, bg, lbl = _LABEL_STYLE.get(cv.label, ("#333", "#eee", cv.label.value))
            cites = ", ".join(cv.claim.cited_chunk_ids) or "none"
            parts.append(
                f"<div style='padding:8px 10px;margin-bottom:6px;border-radius:5px;background:{bg};color:{fg};'>"
                f"<b>[{lbl}]</b> {html.escape(cv.claim.clean_text)}<br/>"
                f"<small>HHEM: <code>{cv.hhem_score:.3f}</code> | Entail: <code>{cv.entailment_prob:.3f}</code> | "
                f"Contra: <code>{cv.contradiction_prob:.3f}</code> | Risk: <code>{cv.claim_risk:.3f}</code> | Citations: <code>{cites}</code>"
                + (f" | CoVe: <code>{cv.cove_consistency:.3f}</code>" if cv.cove_consistency is not None else "")
                + "</small></div>"
            )

    if res.con_draft and res.con_draft.chunk_notes:
        parts.append("<h4>Chain-of-Note (CoN) Reading Notes</h4><ul>")
        for cid, note in res.con_draft.chunk_notes.items():
            parts.append(f"<li><b>[{html.escape(cid)}]:</b> {html.escape(note)}</li>")
        parts.append("</ul>")

    if res.fewl_breakdown:
        fb = res.fewl_breakdown
        parts.append(
            "<h4>FEWL Reference-Free Breakdown</h4>"
            f"<p>Selected FEWL Score: <code>{fb.selected_fewl_score:.4f}</code> | "
            f"Truthfulness Term: <code>{fb.truthfulness_term:.4f}</code> | "
            f"Laziness Penalty: <code>{fb.laziness_penalty_term:.4f}</code> | "
            f"IW/CO Pairs: <code>{fb.iw_pairs_count}</code> | "
            f"KNN Neighbors: <code>{fb.knn_neighbors_used}</code></p>"
        )

    if res.dropped_chunks:
        parts.append(
            f"<p><b>Relevance Gate Filtered Noise:</b> Dropped {len(res.dropped_chunks)} low-relevance chunk(s) below <code>tau_rel</code> "
            f"(max prob: <code>{max(c.relevance_prob for c in res.dropped_chunks):.3f}</code>).</p>"
        )

    if res.repair_actions:
        parts.append(f"<p><b>RARR Repair Actions:</b> <code>{html.escape(json.dumps(res.repair_actions))}</code></p>")

    parts.append("<h4>Latency Profile</h4><ul>")
    for st, dur in res.stage_latencies_ms.items():
        parts.append(f"<li><b>{html.escape(st)}:</b> {dur:.1f} ms</li>")
    parts.append(f"<li><b>Total:</b> {res.total_latency_ms:.1f} ms</li></ul></div>")
    return "".join(parts)


def format_evidence_markdown(res: ControllerResult) -> str:
    if not res.accepted_chunks:
        return "_No external chunks passed the relevance gate (routed cleanly to Parametric + FEWL)._"
    lines = []
    for chunk in res.accepted_chunks:
        lines.append(
            f"**[{chunk.chunk_id}]** *(Relevance Prob: `{chunk.relevance_prob:.3f}`, Source: `{chunk.source}`)*\n\n> {chunk.text}"
        )
    return "\n\n---\n\n".join(lines)


def build_demo_app(controller: VeritasController) -> gr.Blocks:
    """Create Gradio Blocks comparison app cleanly decoupled from model loading."""

    def run_comparison(
        query: str,
        user_context: str,
        layer: str,
        lambda_penalty: float,
        cad_alpha: float,
        use_fewl_icl: bool,
        allow_corpus_retrieval: bool,
    ) -> Tuple[str, str, str, str, str, str]:
        if not query or not query.strip():
            return "Please enter a question.", "", "IDLE", "", "", ""

        provided = (
            [p.strip() for p in re.split(r"\r?\n\s*---\s*\r?\n", user_context) if p.strip()]
            if user_context and user_context.strip()
            else None
        )

        # Raw L0 Instruct baseline
        raw_res = controller.run(
            query=query.strip(),
            layer="L0",
            provided_context=provided,
        )
        # Controlled VERITAS run at chosen layer
        ctrl_res = controller.run(
            query=query.strip(),
            layer=layer,
            provided_context=provided,
            lambda_penalty=float(lambda_penalty),
            cad_alpha=float(cad_alpha),
            use_fewl_icl=bool(use_fewl_icl),
            allow_corpus_retrieval=bool(allow_corpus_retrieval),
        )

        raw_out = raw_res.final_answer
        ctrl_out = ctrl_res.final_answer
        decision_str = f"ROUTE: {ctrl_res.route.value.upper()} | DECISION: {ctrl_res.decision.upper()}"
        risk_summary = f"Risk: {ctrl_res.risk_score:.3f} (Break-even: {ctrl_res.threshold:.3f})"
        evidence_md = format_evidence_markdown(ctrl_res)
        diag_html = format_diagnostics_html(ctrl_res)
        return raw_out, ctrl_out, decision_str, risk_summary, evidence_md, diag_html

    with gr.Blocks(title="VERITAS: Dual-Route Hallucination Mitigation") as demo:
        gr.Markdown("# VERITAS: Dual-Route Hallucination Mitigation & Attribution")
        gr.Markdown(
            "**100% Local Stack** (`Qwen/Qwen2.5-3B-Instruct` 4-bit + `HHEM-2.1-Open` + `DeBERTa-v3 NLI` + `FEWL` + `CAD` + `RARR`).\n"
            "Paste optional evidence passages below (separated by `---`) or leave blank to test Relevance Gating and Parametric+FEWL."
        )

        with gr.Row():
            with gr.Column(scale=1):
                query_box = gr.Textbox(label="Question / Prompt", lines=2, placeholder="e.g. What is the 3rd letter in the alphabet?")
                context_box = gr.Textbox(
                    label="Optional Source Evidence (separate multiple chunks with ---)",
                    lines=4,
                    placeholder="Leave blank for Parametric / Open Corpus routing, or paste context for RAGTruth / NQ-Swap testing.",
                )
                with gr.Row():
                    layer_dd = gr.Dropdown(choices=["L0", "L1", "L2", "L3", "L4"], value="L4", label="Ablation Layer")
                    lambda_slider = gr.Slider(minimum=1.0, maximum=9.0, value=3.0, step=1.0, label="Penalty Multiplier (λ)")
                with gr.Row():
                    cad_slider = gr.Slider(minimum=0.0, maximum=1.5, value=0.5, step=0.1, label="CAD Contrast Weight (α)")
                with gr.Row():
                    icl_chk = gr.Checkbox(value=True, label="Enable FEWL-ICL")
                    corpus_chk = gr.Checkbox(value=True, label="Allow Corpus Retrieval")
                run_btn = gr.Button("Run Live Comparison", variant="primary")

            with gr.Column(scale=1):
                with gr.Row():
                    raw_output = gr.Textbox(label="Unmitigated L0 Baseline (Qwen2.5-3B-Instruct)", lines=3)
                    veritas_output = gr.Textbox(label="VERITAS Controlled Output", lines=3)
                with gr.Row():
                    decision_box = gr.Textbox(label="Route & Controller Decision")
                    risk_box = gr.Textbox(label="Calibrated Risk vs Break-Even Threshold")
                with gr.Accordion("Evidence Passages Passing Relevance Gate", open=True):
                    evidence_view = gr.Markdown()
                with gr.Accordion("Per-Claim Entailment Heatmap, CoN & FEWL Trace", open=True):
                    diagnostics_view = gr.HTML()

        run_btn.click(
            fn=run_comparison,
            inputs=[query_box, context_box, layer_dd, lambda_slider, cad_slider, icl_chk, corpus_chk],
            outputs=[raw_output, veritas_output, decision_box, risk_box, evidence_view, diagnostics_view],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch VERITAS interactive Gradio demo.")
    parser.add_argument("--config", type=str, default="configs/veritas_config.yaml")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Expose public Gradio share link (useful on Colab).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    controller = build_runtime_controller(cfg)
    app = build_demo_app(controller)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
