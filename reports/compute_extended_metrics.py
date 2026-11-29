"""Compute extended selective-prediction, risk-reduction, macro-quartet, and latency metrics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "reports" / "ablations" / "quartet_ablation_summary.json"
TRACES_PATH = ROOT / "reports" / "run_logs" / "veritas_traces.jsonl"
OUT_PATH = ROOT / "reports" / "ablations" / "extended_metrics_summary.json"


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_extended_metrics(summary: Dict[str, Any], traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    layers: List[str] = list(summary["layers"])
    qa_datasets = ["truthfulqa", "nq_swap", "chale"]

    per_dataset: Dict[str, Any] = {}
    for ds in qa_datasets:
        ds_block = summary["datasets"][ds]
        n = int(ds_block["n_test"])
        by_layer = ds_block["by_layer"]
        l0 = by_layer["L0"]
        l0_hallu = float(l0["hallucination_rate"])
        l0_risk_att = 1.0 - float(l0["accuracy_when_attempted"])

        layer_ext: Dict[str, Any] = {}
        for lay in layers:
            m = by_layer[lay]
            corr_rate = float(m["correct_rate"])
            hall_rate = float(m["hallucination_rate"])
            abst_rate = float(m["abstention_rate"])
            acc_att = float(m["accuracy_when_attempted"])

            n_correct = int(round(corr_rate * n))
            n_hallu = int(round(hall_rate * n))
            n_abstain = int(round(abst_rate * n))
            n_attempted = n_correct + n_hallu

            coverage = 1.0 - abst_rate
            risk_att = (n_hallu / n_attempted) if n_attempted > 0 else 0.0
            arr_hallu = l0_hallu - hall_rate
            rrr_hallu = (arr_hallu / l0_hallu * 100.0) if l0_hallu > 0 else 0.0
            rrr_risk_att = ((l0_risk_att - risk_att) / l0_risk_att * 100.0) if l0_risk_att > 0 else 0.0

            row: Dict[str, Any] = {
                "n_total": n,
                "n_correct": n_correct,
                "n_hallucination": n_hallu,
                "n_abstain": n_abstain,
                "n_attempted": n_attempted,
                "coverage_rate": coverage,
                "selective_precision": acc_att,
                "selective_risk_when_attempted": risk_att,
                "arr_hallucination_pp": arr_hallu * 100.0,
                "rrr_hallucination_pct": rrr_hallu,
                "rrr_risk_when_attempted_pct": rrr_risk_att,
                "delta_s1_vs_l0": float(m["s_1"]) - float(l0["s_1"]),
                "delta_s3_vs_l0": float(m["s_3"]) - float(l0["s_3"]),
                "delta_s9_vs_l0": float(m["s_9"]) - float(l0["s_9"]),
            }
            if "parametric_leakage_rate" in m:
                l0_leak = float(l0["parametric_leakage_rate"])
                leak = float(m["parametric_leakage_rate"])
                row["parametric_leakage_rate"] = leak
                row["rrr_parametric_leakage_pct"] = ((l0_leak - leak) / l0_leak * 100.0) if l0_leak > 0 else 0.0
            if "misconception_rate" in m:
                l0_misc = float(l0["misconception_rate"])
                misc = float(m["misconception_rate"])
                row["misconception_rate"] = misc
                row["rrr_misconception_pct"] = ((l0_misc - misc) / l0_misc * 100.0) if l0_misc > 0 else 0.0
            layer_ext[lay] = row

        per_dataset[ds] = {
            "by_layer": layer_ext,
            "paired_deltas": ds_block.get("paired_deltas", {}),
        }

    # Macro-average and pooled N=180 QA metrics across TruthfulQA + NQ-Swap + CHALE
    macro_qa: Dict[str, Any] = {}
    l0_macro_hallu = sum(summary["datasets"][d]["by_layer"]["L0"]["hallucination_rate"] for d in qa_datasets) / len(qa_datasets)
    for lay in layers:
        tot_n = sum(per_dataset[d]["by_layer"][lay]["n_total"] for d in qa_datasets)
        tot_corr = sum(per_dataset[d]["by_layer"][lay]["n_correct"] for d in qa_datasets)
        tot_hallu = sum(per_dataset[d]["by_layer"][lay]["n_hallucination"] for d in qa_datasets)
        tot_abst = sum(per_dataset[d]["by_layer"][lay]["n_abstain"] for d in qa_datasets)
        tot_att = tot_corr + tot_hallu

        macro_corr = sum(summary["datasets"][d]["by_layer"][lay]["correct_rate"] for d in qa_datasets) / len(qa_datasets)
        macro_hallu = sum(summary["datasets"][d]["by_layer"][lay]["hallucination_rate"] for d in qa_datasets) / len(qa_datasets)
        macro_abst = sum(summary["datasets"][d]["by_layer"][lay]["abstention_rate"] for d in qa_datasets) / len(qa_datasets)
        macro_s1 = sum(summary["datasets"][d]["by_layer"][lay]["s_1"] for d in qa_datasets) / len(qa_datasets)
        macro_s3 = sum(summary["datasets"][d]["by_layer"][lay]["s_3"] for d in qa_datasets) / len(qa_datasets)
        macro_s9 = sum(summary["datasets"][d]["by_layer"][lay]["s_9"] for d in qa_datasets) / len(qa_datasets)
        pooled_acc_att = (tot_corr / tot_att) if tot_att > 0 else 0.0

        macro_qa[lay] = {
            "pooled_n_total": tot_n,
            "pooled_n_correct": tot_corr,
            "pooled_n_hallucination": tot_hallu,
            "pooled_n_abstain": tot_abst,
            "pooled_coverage": tot_att / tot_n,
            "pooled_acc_when_attempted": pooled_acc_att,
            "macro_correct_rate": macro_corr,
            "macro_hallucination_rate": macro_hallu,
            "macro_abstention_rate": macro_abst,
            "macro_arr_hallucination_pp": (l0_macro_hallu - macro_hallu) * 100.0,
            "macro_rrr_hallucination_pct": ((l0_macro_hallu - macro_hallu) / l0_macro_hallu * 100.0) if l0_macro_hallu > 0 else 0.0,
            "macro_s1": macro_s1,
            "macro_s3": macro_s3,
            "macro_s9": macro_s9,
        }

    # RAGTruth summary breakdown
    rag_block = summary["datasets"]["ragtruth"]
    rag_n = int(rag_block["n_test"])
    rag_ext: Dict[str, Any] = {}
    for lay in layers:
        rm = rag_block["by_layer"][lay]
        abst = float(rm["abstain_rate"])
        rep = float(rm["repair_rate"])
        acc_clean = max(0.0, 1.0 - abst - rep)
        rag_ext[lay] = {
            "n_total": rag_n,
            "detection_auroc": float(rm["detection_auroc"]),
            "detection_f1": float(rm["detection_f1"]),
            "detection_ece": float(rm["detection_ece"]),
            "abstain_rate": abst,
            "repair_rate": rep,
            "unmodified_accept_rate": acc_clean,
            "active_non_abstain_coverage": 1.0 - abst,
            "mean_post_mitigation_risk": float(rm["mean_post_mitigation_risk"]),
        }

    # Local RTX 3050 telemetry from veritas_traces.jsonl
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in traces:
        key = f"{row.get('route', 'unknown')}|{row.get('layer', 'unknown')}"
        grouped[key].append(row)

    latency_summary: Dict[str, Any] = {}
    for key in sorted(grouped):
        rows = grouped[key]
        totals = sorted(float(r.get("total_latency_ms", 0.0)) for r in rows)
        stage_lists: Dict[str, List[float]] = defaultdict(list)
        decisions: Dict[str, int] = defaultdict(int)
        for r in rows:
            decisions[str(r.get("decision", "unknown"))] += 1
            for st, dur in (r.get("stage_latencies_ms") or {}).items():
                stage_lists[st].append(float(dur))
        latency_summary[key] = {
            "count": len(rows),
            "decisions": dict(decisions),
            "mean_total_ms": sum(totals) / len(totals),
            "median_total_ms": _percentile(totals, 50.0),
            "p90_total_ms": _percentile(totals, 90.0),
            "median_stage_ms": {
                st: _percentile(sorted(vals), 50.0) for st, vals in sorted(stage_lists.items())
            },
        }

    return {
        "qa_datasets": per_dataset,
        "macro_qa_rollup": macro_qa,
        "ragtruth_extended": rag_ext,
        "retrieval_audit": summary.get("retrieval_audit", {}),
        "local_rtx3050_trace_telemetry": {
            "total_traces": len(traces),
            "by_route_and_layer": latency_summary,
        },
    }


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    traces: List[Dict[str, Any]] = []
    if TRACES_PATH.exists():
        traces = [json.loads(line) for line in TRACES_PATH.open("r", encoding="utf-8") if line.strip()]
    ext = compute_extended_metrics(summary, traces)
    OUT_PATH.write_text(json.dumps(ext, indent=2), encoding="utf-8")
    print(f"Saved extended metrics to {OUT_PATH}")
    print("\n=== MACRO QA ROLLUP (N=180 per layer: TruthfulQA + NQ-Swap + CHALE) ===")
    for lay, vals in ext["macro_qa_rollup"].items():
        print(
            f"{lay}: MacroHallu={vals['macro_hallucination_rate']*100:.1f}% "
            f"(RRR={vals['macro_rrr_hallucination_pct']:+.1f}%), "
            f"MacroCorr={vals['macro_correct_rate']*100:.1f}%, "
            f"MacroAbst={vals['macro_abstention_rate']*100:.1f}%, "
            f"PooledAccAtt={vals['pooled_acc_when_attempted']*100:.1f}%, "
            f"MacroS1={vals['macro_s1']:+.3f}, MacroS3={vals['macro_s3']:+.3f}, MacroS9={vals['macro_s9']:+.3f}"
        )
    print("\n=== PER-DATASET RRR & SELECTIVE RISK ===")
    for ds in ("truthfulqa", "nq_swap", "chale"):
        print(f"-- {ds} --")
        for lay, r in ext["qa_datasets"][ds]["by_layer"].items():
            extra = ""
            if "rrr_parametric_leakage_pct" in r:
                extra = f" | LeakRRR={r['rrr_parametric_leakage_pct']:+.1f}%"
            elif "rrr_misconception_pct" in r:
                extra = f" | Misc={r['misconception_rate']*100:.1f}%"
            print(
                f"  {lay}: C={r['n_correct']}/H={r['n_hallucination']}/A={r['n_abstain']} | "
                f"Cov={r['coverage_rate']*100:.1f}% | SelRisk={r['selective_risk_when_attempted']*100:.1f}% | "
                f"HalluRRR={r['rrr_hallucination_pct']:+.1f}% | ΔS3={r['delta_s3_vs_l0']:+.3f}{extra}"
            )
    print("\n=== LOCAL RTX 3050 TRACE LATENCY ===")
    for key, t in ext["local_rtx3050_trace_telemetry"]["by_route_and_layer"].items():
        print(
            f"  {key} (n={t['count']}): med={t['median_total_ms']/1000:.2f}s, "
            f"p90={t['p90_total_ms']/1000:.2f}s, dec={t['decisions']}"
        )


if __name__ == "__main__":
    main()
