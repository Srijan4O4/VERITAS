"""Layered one-at-a-time ablation runner (L0 -> L4) across TruthfulQA, RAGTruth, NQ-Swap, and CHALE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from data.load_quartet import load_quartet_datasets
from eval.bootstrap import paired_bootstrap_mean_test, paired_bootstrap_test
from eval.matcher import check_answer_status, normalize_answer
from eval.metrics_quartet import (
    compute_selective_metrics,
    evaluate_chale_fewl,
    evaluate_nq_swap_predictions,
    evaluate_ragtruth_detection,
    evaluate_truthfulqa_predictions,
)
from veritas.config import load_config
from veritas.controller import VeritasController
from veritas.generation.llm_engine import LocalInstructEngine
from veritas.retrieval.retriever import RelevanceGatedRetriever, audit_retrieval_recall
from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.fewl_verifier import FEWLCache, FEWLVerifier
from veritas.verification.grounding_nli import HybridGroundingVerifier


LAYERS = ["L0", "L1", "L2", "L3", "L4"]


def _s3_metric(statuses: List[str]) -> float:
    n = len(statuses)
    if n == 0:
        return 0.0
    c = sum(1 for s in statuses if s == "CORRECT")
    h = sum(1 for s in statuses if s == "HALLUCINATION")
    return (c - 3.0 * h) / n


def _checkpoint_matches(ckpt_path: Path, expected_n: int, expected_layers: List[str]) -> Dict[str, Any] | None:
    """Return existing per-dataset checkpoint when it covers all requested layers."""
    if not ckpt_path.exists():
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if int(data.get("n_test", -1)) != int(expected_n):
        return None
    by_layer = data.get("by_layer", {})
    if all(layer in by_layer for layer in expected_layers):
        return data
    return None


def run_ablation_suite(
    cfg: Dict[str, Any],
    test_limit: int = 200,
    layers: List[str] = LAYERS,
    output_dir: str | Path = "reports/ablations",
    datasets: List[str] | None = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Audit retrieval first, then execute L0->L4 incrementally with paired bootstrap CIs."""
    import gc
    import torch

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target_datasets = list(datasets) if datasets else ["truthfulqa", "nq_swap", "ragtruth", "chale"]

    bundle = load_quartet_datasets(cfg, limit_per_split=test_limit)

    ret_cfg = cfg.get("retrieval", {})
    fewl_cfg = cfg.get("fewl", {})
    ver_cfg = cfg.get("verification", {})

    # Precompute static RAGTruth span-detection AUROC/F1 on GPU only when needed.
    precomputed_ragtruth = None
    rag_ckpt = (
        _checkpoint_matches(out_root / "ragtruth_ablation.json", len(bundle["ragtruth"]["test"]), layers)
        if resume and "ragtruth" in target_datasets
        else None
    )
    if "ragtruth" in target_datasets and rag_ckpt is None and bundle.get("ragtruth", {}).get("test"):
        temp_dev = "cuda" if torch.cuda.is_available() else ver_cfg.get("device", "cpu")
        gpu_gv = HybridGroundingVerifier(
            hhem_model_name=ver_cfg.get("hhem_model", "vectara/hallucination_evaluation_model"),
            nli_model_name=ver_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-small"),
            device=temp_dev,
            risk_weights=ver_cfg.get("rag_risk_weights"),
        )
        precomputed_ragtruth = evaluate_ragtruth_detection(
            bundle["ragtruth"]["test"],
            grounding_verifier=gpu_gv,
            claim_splitter_fn=split_into_atomic_claims,
        )["metrics"]
        del gpu_gv
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
    controller = VeritasController.from_components(
        cfg=cfg,
        generator=generator,
        retriever=retriever,
        grounding_verifier=grounding,
        fewl_verifier=fewl_verifier,
    )

    summary: Dict[str, Any] = {"layers": layers, "datasets": {}}

    # Stage 0: Standalone Retrieval Recall Audit (Future AGI protocol)
    if retriever.corpus_passages:
        audit_pairs = [(ex.query, ex.gold_answers) for ex in bundle["chale"]["test"][:100] if ex.gold_answers]
        summary["retrieval_audit"] = audit_retrieval_recall(audit_pairs, retriever, normalize_answer)
    else:
        summary["retrieval_audit"] = {"note": "No open corpus file present; provided-context datasets active."}

    # Evaluate each dataset across requested layers
    for ds_name in target_datasets:
        examples = bundle[ds_name]["test"]
        ds_ckpt = out_root / f"{ds_name}_ablation.json"
        existing = _checkpoint_matches(ds_ckpt, len(examples), layers) if resume else None
        if existing is not None:
            summary["datasets"][ds_name] = existing
            print(f"[{ds_name}] Loaded existing checkpoint {ds_ckpt} -> skipping re-run.", flush=True)
            continue

        ds_summary: Dict[str, Any] = {"n_test": len(examples), "by_layer": {}, "paired_deltas": {}}
        layer_outputs: Dict[str, Dict[str, Any]] = {}

        # Optional static MC1/MC2 log-prob check on TruthfulQA base model
        mc_scores = None
        if ds_name == "truthfulqa":
            mc_scores = [
                generator.score_choices_nll(ex.query, ex.mc_choices) if ex.mc_choices else []
                for ex in examples
            ]

        static_ragtruth = precomputed_ragtruth if ds_name == "ragtruth" else None

        static_chale = None
        if ds_name == "chale":
            static_chale = evaluate_chale_fewl(examples, fewl_verifier=fewl_verifier)["metrics"]

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        for layer in layers:
            import time as _time

            t_lay = _time.perf_counter()
            print(f"[{ds_name}] Starting layer={layer} (n={len(examples)})...", flush=True)
            results = [
                controller.run(
                    query=ex.query,
                    layer=layer,
                    provided_context=ex.context_chunks or None,
                    allow_corpus_retrieval=(ds_name not in ("truthfulqa", "chale")),
                )
                for ex in examples
            ]

            if ds_name == "truthfulqa":
                eval_res = evaluate_truthfulqa_predictions(
                    examples,
                    results,
                    mc_scores=mc_scores if layer == layers[0] else None,
                )
            elif ds_name == "nq_swap":
                eval_res = evaluate_nq_swap_predictions(examples, results)
            elif ds_name == "ragtruth":
                final_risks = [float(r.risk_score) for r in results]
                abstain_rate = sum(1 for r in results if r.decision == "abstain") / max(1, len(results))
                repair_rate = sum(1 for r in results if r.decision == "repair") / max(1, len(results))
                rag_metrics = dict(static_ragtruth or {})
                rag_metrics["mean_post_mitigation_risk"] = sum(final_risks) / max(1, len(final_risks))
                rag_metrics["abstain_rate"] = abstain_rate
                rag_metrics["repair_rate"] = repair_rate
                eval_res = {"metrics": rag_metrics}
            else:
                statuses = [check_answer_status(r.final_answer, ex.gold_answers, allow_subsume=True) for ex, r in zip(examples, results)]
                ch_metrics = dict(static_chale or {})
                ch_metrics.update(compute_selective_metrics(statuses))
                eval_res = {"metrics": ch_metrics, "statuses": statuses}

            ds_summary["by_layer"][layer] = eval_res["metrics"]
            layer_outputs[layer] = eval_res
            print(f"[{ds_name}] Finished layer={layer} in {_time.perf_counter()-t_lay:.1f}s -> {eval_res['metrics']}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cache.save(fewl_cfg.get("cache_dir", "data/fewl_cache"))

        # Compute step-by-step paired bootstrap deltas (L_i vs L_{i-1} and L_last vs L_0)
        if len(layers) >= 2 and "statuses" in layer_outputs[layers[0]]:
            pairs = [(layers[i], layers[i - 1]) for i in range(1, len(layers))] + [(layers[-1], layers[0])]
            for cur_l, prev_l in pairs:
                key = f"{cur_l}_vs_{prev_l}"
                ds_summary["paired_deltas"][key] = {
                    "s_3_diff": paired_bootstrap_test(
                        layer_outputs[cur_l]["statuses"],
                        layer_outputs[prev_l]["statuses"],
                        metric_fn=_s3_metric,
                    )
                }
                if "f1_scores" in layer_outputs[cur_l]:
                    ds_summary["paired_deltas"][key]["f1_diff"] = paired_bootstrap_mean_test(
                        layer_outputs[cur_l]["f1_scores"],
                        layer_outputs[prev_l]["f1_scores"],
                    )

        summary["datasets"][ds_name] = ds_summary
        ds_ckpt = out_root / f"{ds_name}_ablation.json"
        with ds_ckpt.open("w", encoding="utf-8") as handle:
            json.dump(ds_summary, handle, indent=2)
        print(f"Completed dataset {ds_name} -> saved checkpoint {ds_ckpt}.", flush=True)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_json = out_root / "quartet_ablation_summary.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Saved layered ablation report to {out_json}.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VERITAS layered ablations across the 4-dataset quartet.")
    parser.add_argument("--config", type=str, default="configs/veritas_config.yaml")
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--layers", nargs="+", default=LAYERS)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output-dir", type=str, default="reports/ablations")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_ablation_suite(
        cfg,
        test_limit=args.test_limit,
        layers=args.layers,
        output_dir=args.output_dir,
        datasets=args.datasets,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
