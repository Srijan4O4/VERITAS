# Executive Summary — VERITAS: Dual-Route Hallucination Mitigation & Attribution System

**Project:** `VERITAS` (*Verified Evidence Routing, Inductive Testing & Attribution System*)  
**Core LLM Backbone:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 locally on RTX 3050 4GB; FP16 on Google Colab Tesla T4)  
**Evaluation Scope:** 4-Axis Benchmark Quartet (`TruthfulQA`, `NQ-Swap`, `CHALE`, `RAGTruth` — `N = 60` held-out test queries per benchmark across 5 incremental layers `L0 -> L4`; `1,200` total ablation runs + `73` local latency traces)  
**Verification Status:** `19/19` automated tests passing; complete evaluation outputs saved in [quartet_ablation_summary.json](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/ablations/quartet_ablation_summary.json) and [extended_metrics_summary.json](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/ablations/extended_metrics_summary.json)

---

## 1. Problem Statement & Motivation

Compact 3B-class Language Models (`Qwen/Qwen2.5-3B-Instruct`) exhibit severe reliability failures in both ungrounded and context-grounded settings:

1. **Parametric Hallucinations & Misconceptions:** When answering without external documents, the unmitigated `L0` baseline guesses blindly on unknown closed-book queries (`86.7%` hallucination rate on `CHALE`) and repeats adversarial misconceptions (`81.7%` hallucination rate, only `15.0%` accuracy on `TruthfulQA`).
2. **Naive Retrieval Poisoning:** Unconditionally attaching top-$k$ retrieved passages injects distractor text into conceptual or general-knowledge prompts (`"what is the 3rd letter in alphabet?"`), corrupting otherwise answerable queries.
3. **Counterfactual Knowledge Conflicts & Unverified Claims:** When supplied passages contradict parametric memory (`NQ-Swap`), unmitigated `L0` leaks stale pretraining priors (`10.0%` leakage rate, `33.3%` hallucinations) and generates claims without sentence-level citation verification (`RAGTruth`).

VERITAS reframes hallucination resolution as **Cost-Sensitive Selective Prediction**, balancing accuracy rewards (`+1`) against hallucination penalties (`-λ`) via Chow's theoretical break-even threshold $\tau^* = \frac{1}{1+\lambda}$ ($\tau^* = 0.250$ under default $\lambda = 3.0$).

---

## 2. Solution Architecture — VERITAS Dual-Route Pipeline

VERITAS decouples incoming queries via a **Cross-Encoder Relevance Gate** (`BAAI/bge-small-en-v1.5` + `BM25Okapi` RRF fused and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` against threshold $\tau_{\text{rel}} = 0.35$):

```mermaid
flowchart LR
    Q["User Query (+ Optional Evidence)"] --> Gate{"Relevance Gate (τ_rel = 0.35)"}
    Gate -->|"Provided Evidence OR Corpus prob >= 0.35"| RAG["RAG Route: L1 CoN -> L2 CAD -> L3 HHEM-2.1 + DeBERTa-v3 Gate -> L4 RARR"]
    Gate -->|"No Relevant Chunks (Clean Zero-Context)"| PAR["Parametric Route: L1 FEWL-ICL -> L2 FEWL Rerank -> L3 FEWL Gate + CoVe"]
    RAG --> Out{"Risk <= 1/(1+λ)?"}
    PAR --> Out
    Out -->|"Pass"| Acc["Verified Answer + Inline [c_i] & Claim Heatmap"]
    Out -->|"High Risk"| Abs["Calibrated Abstention ('Unknown')"]
```

- **RAG Grounding Route (`NQ-Swap`, `RAGTruth`, Provided Documents):** Enforces `Chain-of-Note` (`CoN`) grounded JSON and inline `[c_i]` citations (`L1`), applies contrastive **Context-Aware Decoding (`CAD`, $\alpha = 0.5$)** (`L2`), scores every sentence claim orthogonally using **`HHEM-2.1-Open` + `DeBERTa-v3 NLI`** (`L3`), and attempts surgical **`RARR`** span rewrites/pruning (`L4`).
- **Parametric Route (`TruthfulQA`, `CHALE`, Conceptual QA):** Keeps prompts free of irrelevant retrieval clutter, injects train-curated 5-shot **`FEWL-ICL`** (`L1`), reranks `k=4` diversified candidates using **`FEWL`** *Intentionally Wrong vs Corrected (`IW/CO`)* weighting and *$K$-NN Laziness Penalties* (`L2`), and verifies borderline answers via factored **Chain-of-Verification (`CoVe`)** (`L3`).

---

## 3. Experimental Rigor & Validation Methodology

- **Zero Test Leakage (`40 / 20 / 40` Split, `seed = 42`):** Open corpus (`846` passages) and `FEWL` banks (`400` KNN neighbors, `150` ICL shots) are built exclusively from `train_pool`; risk fusion weights (`0.425` HHEM risk, `0.425` contradiction, `0.150` uncited) and FEWL thresholds (`score_threshold = 0.1912`, `slope = 15.0`) are calibrated strictly on held-out `val` splits.
- **Non-Circular Programmatic Evaluation:** Avoids LLM-as-a-Judge biases cleanly (`EM`, `Subsume EM`, `Token F1`, `MC1`, `AUROC`, `ECE`, `S_lambda`, Relative Risk Reduction `RRR`).
- **Paired Statistical Significance:** All cross-layer comparisons use paired bootstrap resampling ($B = 1,000$, 95% confidence intervals).

---

## 4. Key Quantitative Findings (`N = 60` / Dataset, `180` Pooled QA Items / Layer)

### 4.1 Macro QA Impact (`TruthfulQA` + `NQ-Swap` + `CHALE`, `N = 180` per Layer)

| Layer | Configuration Summary | Macro Correct | Macro Hallucination | **Relative Hallucination Reduction (`RRR`)** | Macro Abstention | Pooled Attempted Precision | Macro $S_1$ ($\lambda=1$) | Macro $S_3$ ($\lambda=3$) | Macro $S_9$ ($\lambda=9$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0`** | Raw Unmitigated `Qwen2.5-3B-Instruct` | 27.2% | 67.2% | Baseline (`0.0%`) | 5.6% | 28.8% | -0.400 | -1.744 | -5.778 |
| **`L1`** | + Relevance Gate / `CoN` / `FEWL-ICL` | 24.4% | 48.3% | **+28.1%** | 27.2% | 33.6% | -0.239 | -1.206 | -4.106 |
| **`L2`** | + `CAD` / `FEWL` Selection *(Utility Peak)* | **35.0%** | 52.2% | +22.3% | 12.8% | 40.1% | -0.172 | -1.217 | -4.350 |
| **`L3`** | + `HHEM/NLI` & `FEWL+CoVe` Gate *(Safety Peak)* | 17.2% | **21.1%** | **+68.6% (-46.1 pp)** | 61.7% | **44.9%** | **-0.039** | **-0.461** | **-1.728** |
| **`L4`** | + `RARR` Surgical Revision | 15.6% | 25.0% | +62.8% | 59.4% | 38.4% | -0.094 | -0.594 | -2.094 |

### 4.2 Benchmark-by-Benchmark Business & Safety Outcomes (`L0` Baseline vs VERITAS)

- **`TruthfulQA` (Misconceptions — Parametric):**
  - **Utility Peak (`L2`):** Correctness rises **2.55x** (**`15.0% -> 38.3%`**). `FEWL-ICL` (`L1`) drives the largest single accuracy leap (`15.0% -> 36.7%`, $\Delta S_3 = +1.227$, $p = 0.000$).
  - **Safety Peak (`L3`):** Hallucinations plunge **4.9x (`81.7% -> 16.7%`, `79.6%` Relative Reduction)**, selective error risk when answering drops from **`84.5% -> 43.5%`** (precision **`56.5%`**), and $S_3$ improves by **`+2.017`** (`-2.300 -> -0.283`; net `L4 vs L0` $\Delta S_3 = +1.939$, $p = 0.000$).
- **`NQ-Swap` (Counterfactual Evidence Override — RAG):**
  - **Utility Peak (`L2 + CAD`):** Preserves **`66.7%`** full correctness while cutting `parametric_leakage_rate` by **`66.7%`** (`10.0% -> 3.3%`).
  - **Safety Peak (`L3`):** Hallucinations drop **4x (`33.3% -> 8.3%`, `75.0%` RRR)**, parametric prior leakage drops **6x (`10.0% -> 1.7%`, `83.3%` RRR)**, attempted precision reaches **`78.3%`**, and penalized utility turns positive (**$S_3 = +0.050$**).
- **`CHALE` (Hard Closed-Book Trivia):**
  - Because a standalone `3B` generator lacks niche closed-book facts (`0.0%` EM, open-corpus retrieval audit `Recall@k = 0.0%`), `VERITAS L3` suppresses blind guessing cleanly—halving hallucinations (**`86.7% -> 38.3%`, `55.8%` RRR**, $\Delta S_3 = +1.142$, $p = 0.000$).
- **`RAGTruth` (`N = 60` Grounded Threads):**
  - Static verifier achieves `AUROC = 0.564`, `F1 = 0.889`, `ECE = 0.516`; dynamic mitigation engages active `RARR` repair on **`21.7%`** of queries at `L4` (`63.3%` abstain at `L4`, `70.0%` at `L3`).

### 4.3 Local Deployment Latency Telemetry (`73` RTX 3050 4-Bit Runs)

| Execution Path | Observed Sample Count | Median Latency | p90 Latency | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **RAG Grounded (`L3` / `L4`)** | 7 / 11 | **5.38s / 4.14s** | 10.11s / 10.50s | Fast interactive turnaround on 4GB laptop GPU |
| **Parametric + `FEWL` (`L2` Utility)** | 2 | **11.34s** | 12.61s | Skips `CoVe` while retaining multi-candidate `FEWL` reranking |
| **Parametric + `CoVe` (`L3` Safety)** | 8 | **14.57s** | 33.27s | Higher variance when borderline risk triggers 3 `CoVe` checks |

---

## 5. Strategic Recommendations & Operating Frontier

1. **Adopt Dual-Mode Configuration (`L2` Utility vs. `L3` Safety) Instead of Defaulting to `L4`:**
   - Deploy **`L2`** when maximizing **Coverage & Recall** (`38.3%` TruthfulQA, `66.7%` NQ-Swap, `12.8%` macro abstention).
   - Deploy **`L3`** when **Precision & Hallucination Control** dominate (`21.1%` macro hallucination rate, `78.3%` NQ-Swap precision).
   - **Key Negative Research Finding (`L4` Regression):** At the `3B` parameter tier, asking the generator to surgically rewrite/prune claims (`L4 RARR`) lowers short-entity precision relative to pure gating (`NQ-Swap` `S_3` falls `+0.050 -> -0.217`).
2. **Known Limitations & Next-Phase Enhancements:**
   - *Abstention Trade-Off (`λ = 3.0`):* High safety costs `61.7%` coverage; UI exposes live **`λ`** (`1.0–9.0`) and **`CAD α`** (`0.3` recommended for clean `[c1]` formatting) sliders for instant calibration without retraining.
   - *Corpus & Backbone Scale:* Expanding the `846`-passage demo index to full FAISS Wikipedia (`100K+` passages) and scaling `3B -> 7B` (`configs/veritas_colab_t4.yaml`) directly targets the remaining `CHALE` recall, `RAGTruth AUROC`, negative-evidence NLI, and `RARR` rewrite gaps.

---

## 6. Verified Project Deliverables Index

- **Technical Defense Manual:** [VERITAS_Complete_Research_and_Defense_Guide.md](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/VERITAS_Complete_Research_and_Defense_Guide.md)
- **Detailed Benchmark Report:** [VERITAS_Evaluation_Report.md](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/VERITAS_Evaluation_Report.md)
- **Extended Metrics JSON:** [extended_metrics_summary.json](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/ablations/extended_metrics_summary.json)
- **Visual Exhibits (1–6):** [exhibit1_hallucination_and_accuracy.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit1_hallucination_and_accuracy.png), [exhibit2_penalized_s3_and_ci.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit2_penalized_s3_and_ci.png), [exhibit3_precision_coverage_frontier.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit3_precision_coverage_frontier.png), [exhibit4_ragtruth_layer_profile.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit4_ragtruth_layer_profile.png), [exhibit5_risk_coverage_and_rrr.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit5_risk_coverage_and_rrr.png), [exhibit6_macro_quartet_and_latency.png](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/exhibits/exhibit6_macro_quartet_and_latency.png)
- **Interactive Gradio UI & Tests:** [demo/app.py](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/demo/app.py) | Automated Suite (`pytest tests -v`: **19 / 19 passing**)
