"""Generate VERITAS quartet ablation exhibits from reports/ablations/quartet_ablation_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "reports" / "ablations" / "quartet_ablation_summary.json"
EXT_SUMMARY_PATH = ROOT / "reports" / "ablations" / "extended_metrics_summary.json"
EXHIBITS_DIR = ROOT / "reports" / "exhibits"


def _pct(val: float) -> float:
    return 100.0 * float(val)


def plot_exhibit1_hallucination_and_accuracy(summary: Dict[str, Any], out_dir: Path) -> Path:
    layers: List[str] = summary["layers"]
    ds_keys = [("truthfulqa", "TruthfulQA (Parametric)"), ("nq_swap", "NQ-Swap (Counterfactual RAG)"), ("chale", "CHALE (Closed-Book Hard)")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    x = np.arange(len(layers))
    w = 0.36

    for ax, (ds_key, title) in zip(axes, ds_keys):
        by_layer = summary["datasets"][ds_key]["by_layer"]
        hallu = [_pct(by_layer[l]["hallucination_rate"]) for l in layers]
        corr = [_pct(by_layer[l]["correct_rate"]) for l in layers]

        b1 = ax.bar(x - w / 2, hallu, width=w, color="#d64541", label="Hallucination (%)")
        b2 = ax.bar(x + w / 2, corr, width=w, color="#2b8a3e", label="Correct (%)")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color="#8a1f1d", fontweight="bold")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color="#1b5e20", fontweight="bold")

        ax.set_xticks(x, layers, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Percentage of Test Samples (%)", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("VERITAS Layered Ablation (L0–L4, N=60/dataset): Hallucination vs Correctness", fontsize=13, fontweight="bold", y=1.06)
    fig.tight_layout()
    out_path = out_dir / "exhibit1_hallucination_and_accuracy.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exhibit2_penalized_s3_and_ci(summary: Dict[str, Any], out_dir: Path) -> Path:
    layers: List[str] = summary["layers"]
    x = np.arange(len(layers))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    styles = [
        ("truthfulqa", "TruthfulQA", "#1f77b4", "o"),
        ("nq_swap", "NQ-Swap", "#2b8a3e", "s"),
        ("chale", "CHALE", "#d9480f", "^"),
    ]
    for ds_key, label, color, marker in styles:
        vals = [summary["datasets"][ds_key]["by_layer"][l]["s_3"] for l in layers]
        ax_left.plot(x, vals, marker=marker, linewidth=2.2, markersize=7, color=color, label=label)
        for xi, yi in zip(x, vals):
            if ds_key == "chale":
                offset = -0.18
            elif ds_key == "truthfulqa" and xi >= 3:
                offset = -0.20
            else:
                offset = 0.09
            ax_left.text(xi, yi + offset, f"{yi:+.2f}", ha="center", fontsize=8.5, color=color, fontweight="bold")

    ax_left.axhline(0.0, color="#495057", linestyle="--", linewidth=1.1, alpha=0.7)
    ax_left.set_xticks(x, layers, fontsize=10)
    ax_left.set_ylim(-2.95, 0.45)
    ax_left.set_ylabel("Strict Penalized Score s_3 = (C - 3H) / N", fontsize=10.5)
    ax_left.set_title("Strict Utility Trajectory (L0 to L4)", fontsize=11.5, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    comparisons = [("L1_vs_L0", "L1 vs L0"), ("L3_vs_L2", "L3 vs L2"), ("L4_vs_L3", "L4 vs L3"), ("L4_vs_L0", "L4 vs L0 (Net)")]
    y_base = np.arange(len(comparisons))
    offsets = [-0.24, 0.0, 0.24]

    for (ds_key, ds_label, color, marker), off in zip(styles, offsets):
        deltas = summary["datasets"][ds_key]["paired_deltas"]
        means, err_low, err_high, sigs = [], [], [], []
        for comp_key, _ in comparisons:
            d = deltas[comp_key]["s_3_diff"]
            m = float(d["mean_diff"])
            lo = float(d["ci_lower"])
            hi = float(d["ci_upper"])
            means.append(m)
            err_low.append(max(0.0, m - lo))
            err_high.append(max(0.0, hi - m))
            sigs.append(bool(d["excludes_zero"]))

        ys = y_base + off
        ax_right.errorbar(
            means,
            ys,
            xerr=[err_low, err_high],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.5,
            label=ds_label,
        )
        for m, yi, sig in zip(means, ys, sigs):
            tag = "*" if sig else "ns"
            ax_right.text(m, yi - 0.08, f"{m:+.2f} ({tag})", ha="center", va="bottom", fontsize=8, color=color, fontweight="bold")

    ax_right.axvline(0.0, color="#212529", linestyle="--", linewidth=1.1)
    ax_right.set_yticks(y_base, [lbl for _, lbl in comparisons], fontsize=10)
    ax_right.set_ylim(-0.65, len(comparisons) - 0.35)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Paired Bootstrap Mean Δs_3 with 95% CI (* excludes 0)", fontsize=10.5)
    ax_right.set_title("Paired Bootstrap Significance (* p < 0.05 CI excludes 0)", fontsize=11.5, fontweight="bold")
    ax_right.grid(axis="x", linestyle="--", alpha=0.35)
    ax_right.legend(loc="lower left", frameon=True, fontsize=9)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "exhibit2_penalized_s3_and_ci.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exhibit3_precision_coverage_frontier(summary: Dict[str, Any], out_dir: Path) -> Path:
    layers: List[str] = summary["layers"]
    x = np.arange(len(layers))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    tqa = summary["datasets"]["truthfulqa"]["by_layer"]
    nq = summary["datasets"]["nq_swap"]["by_layer"]

    tqa_acc = [_pct(tqa[l]["accuracy_when_attempted"]) for l in layers]
    tqa_abs = [_pct(tqa[l]["abstention_rate"]) for l in layers]
    nq_acc = [_pct(nq[l]["accuracy_when_attempted"]) for l in layers]
    nq_abs = [_pct(nq[l]["abstention_rate"]) for l in layers]

    ax_left.plot(x, nq_acc, marker="s", linewidth=2.2, color="#2b8a3e", label="NQ-Swap Accuracy When Attempted (%)")
    ax_left.plot(x, tqa_acc, marker="o", linewidth=2.2, color="#1f77b4", label="TruthfulQA Accuracy When Attempted (%)")
    ax_left.plot(x, nq_abs, marker="s", linestyle="--", linewidth=1.8, color="#8ce99a", label="NQ-Swap Abstention Rate (%)")
    ax_left.plot(x, tqa_abs, marker="o", linestyle="--", linewidth=1.8, color="#74c0fc", label="TruthfulQA Abstention Rate (%)")

    for xi, (na, ta) in enumerate(zip(nq_acc, tqa_acc)):
        n_off = 3.2 if xi == 4 else 2.2
        ax_left.text(xi, na + n_off, f"{na:.1f}%", ha="center", fontsize=8.5, color="#1b5e20", fontweight="bold")
        ax_left.text(xi, ta - 5.4, f"{ta:.1f}%", ha="center", fontsize=8.5, color="#1864ab", fontweight="bold")

    ax_left.set_xticks(x, layers, fontsize=10)
    ax_left.set_ylim(0, 102)
    ax_left.set_ylabel("Percentage (%)", fontsize=10.5)
    ax_left.set_title("Selective Precision vs Abstention Frontier", fontsize=11.5, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    leak = [_pct(nq[l]["parametric_leakage_rate"]) for l in layers]
    bars = ax_right.bar(x, leak, width=0.52, color=["#e03131", "#f08c00", "#f08c00", "#2f9e44", "#2f9e44"])
    for bar, val in zip(bars, leak):
        ax_right.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax_right.set_xticks(x, layers, fontsize=10)
    ax_right.set_ylim(0, 12.5)
    ax_right.set_ylabel("Parametric Prior Leakage Rate (%)", fontsize=10.5)
    ax_right.set_title("NQ-Swap Counterfactual Prior Leakage (6x Drop L0->L3)", fontsize=11.5, fontweight="bold")
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "exhibit3_precision_coverage_frontier.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exhibit4_ragtruth_layer_profile(summary: Dict[str, Any], out_dir: Path) -> Path:
    layers: List[str] = summary["layers"]
    rag = summary["datasets"]["ragtruth"]["by_layer"]
    x = np.arange(len(layers))

    abstain = [_pct(rag[l]["abstain_rate"]) for l in layers]
    repair = [_pct(rag[l]["repair_rate"]) for l in layers]
    risk = [100.0 * float(rag[l]["mean_post_mitigation_risk"]) for l in layers]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    w = 0.26
    b1 = ax.bar(x - w, abstain, width=w, color="#495057", label="Abstention Rate (%)")
    b2 = ax.bar(x, repair, width=w, color="#f08c00", label="RARR Repair Rate (%)")
    b3 = ax.bar(x + w, risk, width=w, color="#d64541", label="Mean Post-Mitigation Risk (x100)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    l0 = rag["L0"]
    note = (
        f"Static RAGTruth Span Detector (N={int(l0['scored_samples'])}): "
        f"AUROC={l0['detection_auroc']:.3f} | F1={l0['detection_f1']:.3f} | ECE={l0['detection_ece']:.3f}"
    )
    ax.text(
        0.5,
        0.95,
        note,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd"),
    )

    ax.set_xticks(x, layers, fontsize=10)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Rate / Scaled Risk (%)", fontsize=10.5)
    ax.set_title("RAGTruth Mitigation Profile Across Layers L0–L4", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), fontsize=9.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "exhibit4_ragtruth_layer_profile.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exhibit5_risk_coverage_and_rrr(ext: Dict[str, Any], out_dir: Path) -> Path:
    layers = ["L0", "L1", "L2", "L3", "L4"]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    for ds_key, label, color, marker in [
        ("truthfulqa", "TruthfulQA (Parametric)", "#1f77b4", "o"),
        ("nq_swap", "NQ-Swap (Counterfactual RAG)", "#2b8a3e", "s"),
    ]:
        cov = [100.0 * ext["qa_datasets"][ds_key]["by_layer"][l]["coverage_rate"] for l in layers]
        sel_risk = [100.0 * ext["qa_datasets"][ds_key]["by_layer"][l]["selective_risk_when_attempted"] for l in layers]
        ax_left.plot(cov, sel_risk, marker=marker, linewidth=2.0, markersize=7.5, color=color, label=label)
        for lay, cx, ry in zip(layers, cov, sel_risk):
            dx, dy = (1.5, 1.8) if ds_key == "truthfulqa" else (-3.5, -4.5)
            if ds_key == "nq_swap" and lay in ("L0", "L2"):
                dx, dy = (-2.0, 2.2)
            ax_left.text(cx + dx, ry + dy, lay, fontsize=8.5, fontweight="bold", color=color)

    ax_left.set_xlim(28, 108)
    ax_left.set_ylim(14, 93)
    ax_left.set_xlabel("Answer Coverage (% Queries Attempted = 1 - Abstain)", fontsize=10.5)
    ax_left.set_ylabel("Selective Risk (% Wrong Among Attempted)", fontsize=10.5)
    ax_left.set_title("Risk-Coverage Trade-Off Curve (Bottom-Right Is Ideal)", fontsize=11.5, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(loc="upper left", frameon=True, fontsize=9)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    show_layers = ["L1", "L2", "L3", "L4"]
    x = np.arange(len(show_layers))
    w = 0.25
    t_rrr = [ext["qa_datasets"]["truthfulqa"]["by_layer"][l]["rrr_hallucination_pct"] for l in show_layers]
    n_rrr = [ext["qa_datasets"]["nq_swap"]["by_layer"][l]["rrr_hallucination_pct"] for l in show_layers]
    c_rrr = [ext["qa_datasets"]["chale"]["by_layer"][l]["rrr_hallucination_pct"] for l in show_layers]

    b1 = ax_right.bar(x - w, t_rrr, width=w, color="#1f77b4", label="TruthfulQA RRR (%)")
    b2 = ax_right.bar(x, n_rrr, width=w, color="#2b8a3e", label="NQ-Swap RRR (%)")
    b3 = ax_right.bar(x + w, c_rrr, width=w, color="#d9480f", label="CHALE RRR (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_right.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax_right.set_xticks(x, show_layers, fontsize=10)
    ax_right.set_ylim(0, 94)
    ax_right.set_ylabel("Relative Hallucination Reduction vs L0 (%)", fontsize=10.5)
    ax_right.set_title("Relative Risk Reduction (RRR) vs Raw L0 Baseline", fontsize=11.5, fontweight="bold")
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)
    ax_right.legend(loc="upper left", frameon=True, fontsize=9)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "exhibit5_risk_coverage_and_rrr.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exhibit6_macro_quartet_and_latency(ext: Dict[str, Any], out_dir: Path) -> Path:
    layers = ["L0", "L1", "L2", "L3", "L4"]
    x = np.arange(len(layers))
    macro = ext["macro_qa_rollup"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    m_hall = [100.0 * macro[l]["macro_hallucination_rate"] for l in layers]
    m_corr = [100.0 * macro[l]["macro_correct_rate"] for l in layers]
    m_att = [100.0 * macro[l]["pooled_acc_when_attempted"] for l in layers]

    ax_left.plot(x, m_hall, marker="o", linewidth=2.4, color="#d64541", label="Macro Hallucination Rate (%)")
    ax_left.plot(x, m_corr, marker="s", linewidth=2.2, color="#2b8a3e", label="Macro Correct Rate (%)")
    ax_left.plot(x, m_att, marker="^", linewidth=2.2, linestyle="--", color="#1f77b4", label="Pooled Attempted Precision (%)")

    for xi, (hv, cv, av) in enumerate(zip(m_hall, m_corr, m_att)):
        ax_left.text(xi, hv + 2.4, f"{hv:.1f}%", ha="center", fontsize=8.5, color="#8a1f1d", fontweight="bold")
        c_off = -5.5 if xi in (0, 3) else 2.2
        ax_left.text(xi, cv + c_off, f"{cv:.1f}%", ha="center", fontsize=8.5, color="#1b5e20", fontweight="bold")
        a_off = 2.6 if xi != 0 else 2.8
        ax_left.text(xi, av + a_off, f"{av:.1f}%", ha="center", fontsize=8.5, color="#1864ab", fontweight="bold")

    ax_left.set_xticks(x, layers, fontsize=10)
    ax_left.set_ylim(0, 82)
    ax_left.set_ylabel("Macro Rate Across 180 QA Items (%)", fontsize=10.5)
    ax_left.set_title("Macro QA Rollup (TruthfulQA + NQ-Swap + CHALE)", fontsize=11.5, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    s1 = [macro[l]["macro_s1"] for l in layers]
    s3 = [macro[l]["macro_s3"] for l in layers]
    s9 = [macro[l]["macro_s9"] for l in layers]
    w = 0.25
    b1 = ax_right.bar(x - w, s1, width=w, color="#4dabf7", label="Casual (λ=1)")
    b2 = ax_right.bar(x, s3, width=w, color="#1c7ed6", label="Balanced (λ=3)")
    b3 = ax_right.bar(x + w, s9, width=w, color="#0b4f8a", label="High-Stakes (λ=9)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_right.text(bar.get_x() + bar.get_width() / 2, h - 0.14, f"{h:.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold")

    ax_right.axhline(0.0, color="#212529", linewidth=1.0)
    ax_right.set_xticks(x, layers, fontsize=10)
    ax_right.set_ylim(-6.5, 0.5)
    ax_right.set_ylabel("Macro Penalized Utility Score S_λ", fontsize=10.5)
    ax_right.set_title("Utility Sensitivity Across Cost Penalties (λ = 1, 3, 9)", fontsize=11.5, fontweight="bold")
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)
    ax_right.legend(loc="lower right", frameon=True, fontsize=9)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "exhibit6_macro_quartet_and_latency.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing summary JSON: {SUMMARY_PATH}")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    EXHIBITS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_exhibit1_hallucination_and_accuracy(summary, EXHIBITS_DIR),
        plot_exhibit2_penalized_s3_and_ci(summary, EXHIBITS_DIR),
        plot_exhibit3_precision_coverage_frontier(summary, EXHIBITS_DIR),
        plot_exhibit4_ragtruth_layer_profile(summary, EXHIBITS_DIR),
    ]
    if EXT_SUMMARY_PATH.exists():
        ext = json.loads(EXT_SUMMARY_PATH.read_text(encoding="utf-8"))
        outputs.extend([
            plot_exhibit5_risk_coverage_and_rrr(ext, EXHIBITS_DIR),
            plot_exhibit6_macro_quartet_and_latency(ext, EXHIBITS_DIR),
        ])
    for path in outputs:
        print(f"Generated {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
