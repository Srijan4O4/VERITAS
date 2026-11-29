"""Generate Phase 1 benchmark chart and high-DPI LaTeX equation graphics for VERITAS deck."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
PHASE1_OUT = ROOT.parent.parent / "compact-language-model-study" / "outputs"
EXHIBITS = ROOT / "reports" / "exhibits"
EQ_DIR = EXHIBITS / "equations"


def render_phase1_chart(out_path: Path) -> Path:
    q72_sum = json.loads((PHASE1_OUT / "qwen2.5-72b" / "summarization" / "evaluation.json").read_text(encoding="utf-8"))
    q15_sum = json.loads((PHASE1_OUT / "qwen2.5-1.5b" / "summarization" / "evaluation.json").read_text(encoding="utf-8"))
    q72_trn = json.loads((PHASE1_OUT / "qwen2.5-72b" / "translation" / "evaluation.json").read_text(encoding="utf-8"))
    q15_trn = json.loads((PHASE1_OUT / "qwen2.5-1.5b" / "translation" / "evaluation.json").read_text(encoding="utf-8"))
    q72_snt = json.loads((PHASE1_OUT / "qwen2.5-72b" / "sentiment" / "evaluation.json").read_text(encoding="utf-8"))
    q15_snt = json.loads((PHASE1_OUT / "qwen2.5-1.5b" / "sentiment" / "evaluation.json").read_text(encoding="utf-8"))
    q72_cod = json.loads((PHASE1_OUT / "qwen2.5-72b" / "code" / "evaluation.json").read_text(encoding="utf-8"))
    q15_cod = json.loads((PHASE1_OUT / "qwen2.5-1.5b" / "code" / "evaluation.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

    metrics = [
        "Summ.\nROUGE-1",
        "Summ.\nMETEOR",
        "Trans.\nBLEU/100",
        "Trans.\nMETEOR",
        "Sent.\nAcc",
        "Code\nPass@1",
        "Code\nPass@5",
    ]
    v72 = [
        100.0 * q72_sum["rouge1"],
        100.0 * q72_sum["meteor"],
        q72_trn["bleu"],
        100.0 * q72_trn["meteor"],
        100.0 * q72_snt["accuracy"],
        100.0 * q72_cod["pass_at_1"],
        100.0 * q72_cod["pass_at_5"],
    ]
    v15 = [
        100.0 * q15_sum["rouge1"],
        100.0 * q15_sum["meteor"],
        q15_trn["bleu"],
        100.0 * q15_trn["meteor"],
        100.0 * q15_snt["accuracy"],
        100.0 * q15_cod["pass_at_1"],
        100.0 * q15_cod["pass_at_5"],
    ]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v72, width=w, color="#2B4C7E", label="Qwen2.5-72B-Instruct (LLM)")
    b2 = ax1.bar(x + w / 2, v15, width=w, color="#0F6E7A", label="Qwen2.5-1.5B-Instruct (CLM)")
    for bars, col in ((b1, "#1C2B3E"), (b2, "#0F6E7A")):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax1.set_xticks(x, metrics, fontsize=8.8)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("Scaled Score (0–100 / BLEU)", fontsize=9.8)
    ax1.set_title("Phase 1 Quality Across 4 NLP Tasks (N = 100 / Task)", fontsize=11, fontweight="bold", color="#121C2B")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ks = np.array([1, 3, 5])
    c72 = [100.0 * q72_cod["pass_at_1"], 100.0 * q72_cod["pass_at_3"], 100.0 * q72_cod["pass_at_5"]]
    c15 = [100.0 * q15_cod["pass_at_1"], 100.0 * q15_cod["pass_at_3"], 100.0 * q15_cod["pass_at_5"]]
    ax2.plot(ks, c72, marker="s", linewidth=2.4, markersize=7.5, color="#2B4C7E", label="72B-Instruct (LLM)")
    ax2.plot(ks, c15, marker="o", linewidth=2.4, markersize=7.5, color="#C85A32", label="1.5B-Instruct (CLM)")
    for kv, y72, y15 in zip(ks, c72, c15):
        ax2.text(kv, y72 + 1.6, f"{y72:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#2B4C7E")
        ax2.text(kv, y15 - 3.3, f"{y15:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#C85A32")

    ax2.annotate(
        "Multi-sample verification cuts gap\n16.0 pp (Pass@1) -> 6.0 pp (Pass@5)",
        xy=(5, 64.0),
        xytext=(1.55, 48.0),
        fontsize=8.3,
        fontweight="bold",
        color="#121C2B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F3F6F9", edgecolor="#0F6E7A"),
        arrowprops=dict(arrowstyle="->", color="#0F6E7A", lw=1.4),
    )
    ax2.set_xticks(ks, ["Pass@1", "Pass@3", "Pass@5"], fontsize=9.5)
    ax2.set_xlim(0.6, 5.4)
    ax2.set_ylim(42, 78)
    ax2.set_ylabel("HumanEval Functional Pass Rate (%)", fontsize=9.8)
    ax2.set_title("Multi-Candidate Verification Bridges Scale Gap", fontsize=11, fontweight="bold", color="#121C2B")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_equation_png(tex_lines: list[str], out_path: Path, bg_hex: str = "#F3F6F9", fg_hex: str = "#121C2B", figsize=(6.2, 1.35), fontsize: int = 13, linespacing: float = 1.65) -> Path:
    fig = plt.figure(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(bg_hex)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_facecolor(bg_hex)
    joined = "\n".join(tex_lines)
    ax.text(0.5, 0.5, joined, ha="center", va="center", fontsize=fontsize, color=fg_hex, linespacing=linespacing)
    fig.savefig(out_path, dpi=300, facecolor=bg_hex, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def main() -> None:
    EXHIBITS.mkdir(parents=True, exist_ok=True)
    EQ_DIR.mkdir(parents=True, exist_ok=True)

    p1 = render_phase1_chart(EXHIBITS / "phase1_benchmark_summary.png")
    print(f"Generated {p1} ({p1.stat().st_size} B)")

    eqs = [
        ("eq_chow.png", [r"$S_\lambda = \frac{\mathrm{Correct} - \lambda \cdot \mathrm{Hallucination}}{N}$", r"$\mathbb{E}[\mathrm{Answer}] = 1 - (1+\lambda)\,p_{\mathrm{wrong}} > 0 \;\Longleftrightarrow\; p_{\mathrm{wrong}} < \frac{1}{1+\lambda} = \tau^*$"], "#F3F6F9", (6.3, 1.55), 13, 1.80),
        ("eq_passk.png", [r"$\mathrm{Pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$  ($n=5$ candidates/problem)"], "#F3F6F9", (5.5, 0.9), 13, 1.45),
        ("eq_rrf_gate.png", [r"$\mathrm{RRF}(d) = \sum_{r \in \{\mathrm{BM25},\,\mathrm{Dense}\}} \frac{1}{60 + \mathrm{rank}_r(d)}$", r"$p_{\mathrm{rel}}(s) = \sigma(\mathrm{clamp}(s, -30, 30)) \geq \tau_{\mathrm{rel}} = 0.35$"], "#FFFFFF", (6.2, 1.65), 12, 2.25),
        ("eq_cad.png", [r"$\ell_{\mathrm{CAD}}(y_t) = (1+\alpha)\log p(y_t \mid c, x, y_{<t}) - \alpha \log p(y_t \mid x, y_{<t})$"], "#FFFFFF", (6.4, 0.95), 12, 1.45),
        ("eq_rag_risk.png", [r"$\mathrm{support}(c, q_j) = 0.5\,\mathrm{HHEM} + 0.5\,P(\mathrm{ent}) - 0.5\,P(\mathrm{con})$", r"$r_j = \mathrm{clip}\!\left(0.425(1-\mathrm{HHEM}) + 0.425\,P(\mathrm{con}) + 0.15\,\mathbb{I}[\mathrm{uncited}] + 0.10\max(0, 1-P_{\mathrm{ent}}-P_{\mathrm{con}}),\;0,1\right)$"], "#FFFFFF", (7.4, 1.45), 11, 1.75),
        ("eq_fewl.png", [r"$r_i = \max_k \mathrm{Sim}(h_i, \mathrm{CO}_k) - \max_k \mathrm{Sim}(h_i, \mathrm{IW}_k),\quad \lambda_i = \mathrm{softmax}(5\,r_i)$", r"$\mathrm{LP}(c) = \frac{1}{K}\sum_{k=1}^{K}\mathrm{Sim}(c, a_{\mathrm{KNN}-k}),\quad \mathrm{FEWL}(c) = \sum_i \tilde{\lambda}_i\!\left[\frac{1}{2}\tanh(\mathrm{Sim}(c, h_i)) - 0.5\cdot\frac{1}{2}\tanh(\mathrm{LP}(c))\right]$"], "#FFFFFF", (8.3, 1.65), 11, 2.10),
        ("eq_cove.png", [r"$p_{\mathrm{FEWL}} = \sigma\left(15.0\,(0.1912 - \mathrm{FEWL}(\hat{y}))\right)$", r"$\mathrm{If}\; 0.20 \leq p_{\mathrm{FEWL}} \leq 0.65:\quad p_{\mathrm{final}} = 0.6\,p_{\mathrm{FEWL}} + 0.4\,(1 - \overline{\mathrm{CoVe}})$"], "#F3F6F9", (6.6, 1.40), 11, 1.80),
    ]
    for name, lines, bg, fs, pt, lgap in eqs:
        out = render_equation_png(lines, EQ_DIR / name, bg_hex=bg, figsize=fs, fontsize=pt, linespacing=lgap)
        print(f"Generated {out.name} ({out.stat().st_size} B)")


if __name__ == "__main__":
    main()
