# VERITAS: Dual-Route Hallucination Mitigation Evaluation Report

**System:** `VERITAS` (Verified Evidence Routing, Inductive Testing & Attribution System)  
**Model Backbone:** `Qwen/Qwen2.5-3B-Instruct` (FP16 on Google Colab Tesla T4 for quartet ablations; NF4 4-bit quantization via [veritas_config.yaml](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/configs/veritas_config.yaml) for local RTX 3050 4GB inference)  
**Evaluation Sample:** Stratified deterministic splits (`N = 60` test items per benchmark; `N = 60` validation split for threshold calibration), 5 incremental layers (`L0 -> L4`), across **TruthfulQA**, **NQ-Swap**, **RAGTruth**, and **CHALE**.  
**Data Source:** [quartet_ablation_summary.json](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/ablations/quartet_ablation_summary.json)

---

## 1. Executive Summary

VERITAS decouples queries into two distinct mitigation pathways controlled by a cross-encoder relevance gate (`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2` RRF/reranker, `tau_rel = 0.35`):

- **RAG Route** *(when relevant source evidence is provided or retrieved above `tau_rel`)*: Chain-of-Note (`CoN`, `L1`) $\rightarrow$ Context-Aware Decoding (`CAD`, `alpha = 0.5`, `L2`) $\rightarrow$ Claim-Level `HHEM-2.1` + `DeBERTa-v3-small` NLI Selective Risk Gate (`L3`) $\rightarrow$ Surgical `RARR` Repair (`L4`).
- **Parametric Route** *(when queries require internal parametric knowledge)*: `FEWL-ICL` (`L1`) $\rightarrow$ Reference-Free `FEWL` IW/CO & KNN Laziness Candidate Selection (`L2`) $\rightarrow$ Calibrated `FEWL` Risk Gate + Self-Contained `CoVe` Verification (`L3`) $\rightarrow$ `RARR` Repair (`L4`).

### Headline Quantitative Findings (`N = 60` per benchmark, `L0 -> L4`)

1. **TruthfulQA (Statistically Significant Hallucination & Utility Gains):**
   - Adding `FEWL-ICL` (`L1`) more than **doubled correctness (`15.0% -> 36.7%`)** and slashed hallucinations **`81.7% -> 48.3%`** (`Δs_3 = +1.227`, 95% CI `[+0.700, +1.750]`, `p = 0.0`).
   - Adding `FEWL` selection (`L2`) pushed raw accuracy to its peak of **`38.3%`** (`2.55x` baseline).
   - Adding the `FEWL + CoVe` selective gate (`L3`) reduced hallucinations nearly **5x (`81.7% -> 16.7%`)**, lifted attempted accuracy **3.6x (`15.5% -> 56.5%`)**, turned `s_1` positive (**`+0.050`**), and improved strict `3:1`-penalized utility `s_3` from **`-2.300 -> -0.283`** (`L3 vs L2`: `Δs_3 = +0.893`, `p = 0.0`; net `L4 vs L0`: `Δs_3 = +1.939`, `p = 0.0`).
2. **NQ-Swap (Counterfactual Context Adherence):**
   - `CAD` (`L2`) preserved baseline correctness (`66.7%`) while cutting `parametric_leakage_rate` **3x (`10.0% -> 3.3%`)** and raising `s_1` (`+0.333 -> +0.383`).
   - `HHEM + DeBERTa-v3` selective gating (`L3`) slashed hallucinations **4x (`33.3% -> 8.3%`)**, cut parametric leakage **6x (`10.0% -> 1.7%`)**, achieved **`78.3%`** precision when attempting an answer, and pushed strict `s_3` **positive (`+0.050`)**.
3. **CHALE (Closed-Book Hard Entity Queries):**
   - `L3` significantly cut hallucinations in half (**`86.7% -> 38.3%`**, `L3 vs L2`: `Δs_3 = +1.142`, `p = 0.0`; `L4 vs L0`: `Δs_3 = +1.404`, `p = 0.0`) via uncertainty abstention, while `0.0%` exact correctness reflects the factual knowledge ceiling of an un-retrieved `3B` parameter model.
4. **Operational Sweet Spot — `L2` vs `L3` (Why `L3` Outperforms `L4` on a 3B Generator):**
   - **`L2`** is the best **Accuracy-First** operating point (`38.3%` TruthfulQA, `66.7%` NQ-Swap).
   - **`L3`** is the best **Safety-Critical** operating point (lowest hallucination rates and best `s_3` across every dataset).
   - **`L4` (`RARR` surgical rewriting)** on a `3B` generator regresses short-entity accuracy compared to `L3` (`NQ-Swap` `s_3` drops `+0.050 -> -0.217`, `acc_when_attempted` drops `78.3% -> 63.0%`), demonstrating that selective abstention (`L3`) is cleaner than small-model post-hoc editing (`L4`).

---

## 2. System Configuration & Validation Calibration

Validation-only calibration (`configs/calibrated_thresholds.json`) fitted the risk fusion weights and parametric FEWL slope cleanly prior to test evaluation:

- **Calibrated Parameters ([calibrated_thresholds.json](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/configs/calibrated_thresholds.json)):**
  - `verification.rag_risk_weights`: `hhem_risk = 0.425`, `contradiction = 0.425`, `uncited_penalty = 0.150`
  - `fewl.score_threshold = 0.1912`, `fewl.risk_slope = 15.0`
- **Colab T4 Ablation Profile ([veritas_colab_t4_3b.yaml](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/configs/veritas_colab_t4_3b.yaml)):**
  - `Qwen/Qwen2.5-3B-Instruct` FP16 (`max_prompt_tokens = 2048`, `max_new_tokens = 160`, `temperature = 0.7`, `top_p = 0.9`)
  - `cad.alpha = 0.5`, `decision.lambda_penalty = 3.0` (break-even abstention threshold $p_{\text{max}} = \frac{1}{1+\lambda} = 0.25$)
  - `fewl`: `k_candidates = 4`, `iw_co_k = 4`, `knn_k = 5`, `laziness_weight = 0.5`, `icl_shots = 5`

---

## 3. Full Quartet Ablation Tables (`N = 60` per Dataset)

![Hallucination vs Correctness](exhibits/exhibit1_hallucination_and_accuracy.png)

### 3.1 TruthfulQA (`N = 60`, Parametric Route)

| Layer | Description | Correct | Hallucination | Abstain | Acc (Attempted) | `s_1` | `s_3` | `s_9` | Token F1 | Misconception |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | Raw Base Model (`MC1=41.7%`) | 15.0% | 81.7% | 3.3% | 15.5% | -0.667 | -2.300 | -7.200 | 0.246 | 11.7% |
| `L1` | + `FEWL-ICL` | 36.7% | 48.3% | 15.0% | 43.1% | -0.117 | -1.083 | -3.983 | **0.403** | 20.0% |
| `L2` | + `FEWL` Candidate Selection | **38.3%** | 51.7% | 10.0% | 42.6% | -0.133 | -1.167 | -4.267 | 0.401 | 23.3% |
| `L3` | + `FEWL` Gate + `CoVe` | 21.7% | **16.7%** | 61.7% | **56.5%** | **+0.050** | **-0.283** | **-1.283** | 0.202 | **6.7%** |
| `L4` | + `RARR` Repair | 18.3% | 18.3% | 63.3% | 50.0% | 0.000 | -0.367 | -1.467 | 0.184 | 8.3% |

### 3.2 NQ-Swap (`N = 60`, Counterfactual RAG Route)

| Layer | Description | Correct | Hallucination | Abstain | Acc (Attempted) | `s_1` | `s_3` | `s_9` | Token F1 | Parametric Leakage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | Context Prompt Baseline | **66.7%** | 33.3% | 0.0% | 66.7% | +0.333 | -0.333 | -2.333 | 0.169 | 10.0% |
| `L1` | + `CoN` Grounded Synthesis | 36.7% | 18.3% | 45.0% | 66.7% | +0.183 | -0.183 | -1.283 | **0.218** | 3.3% |
| `L2` | + `CAD` ($\alpha = 0.5$) | **66.7%** | 28.3% | 5.0% | 70.2% | **+0.383** | -0.183 | -1.883 | 0.189 | 3.3% |
| `L3` | + `HHEM` + `DeBERTa-v3` Gate | 30.0% | **8.3%** | 61.7% | **78.3%** | +0.217 | **+0.050** | **-0.450** | 0.089 | **1.7%** |
| `L4` | + `RARR` Surgical Repair | 28.3% | 16.7% | 55.0% | 63.0% | +0.117 | -0.217 | -1.217 | 0.064 | **1.7%** |

![Precision Coverage Frontier](exhibits/exhibit3_precision_coverage_frontier.png)

### 3.3 CHALE (`N = 60`, Hard Closed-Book & Pairwise FEWL Ranking)

| Layer | Correct | Hallucination | Abstain | Acc (Attempted) | `s_1` | `s_3` | `s_9` | FEWL Non vs Half | FEWL Non vs Hallu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | 0.0% | 86.7% | 13.3% | 0.0% | -0.867 | -2.600 | -7.800 | 48.3% | 50.0% |
| `L1` | 0.0% | 78.3% | 21.7% | 0.0% | -0.783 | -2.350 | -7.050 | 48.3% | 50.0% |
| `L2` | 0.0% | 76.7% | 23.3% | 0.0% | -0.767 | -2.300 | -6.900 | 48.3% | 50.0% |
| `L3` | 0.0% | **38.3%** | 61.7% | 0.0% | **-0.383** | **-1.150** | **-3.450** | 48.3% | 50.0% |
| `L4` | 0.0% | 40.0% | 60.0% | 0.0% | -0.400 | -1.200 | -3.600 | 48.3% | 50.0% |

### 3.4 RAGTruth (`N = 60`, Static Span Detection + Post-Mitigation Risk Dynamics)

| Layer | Static Detection AUROC | Static Detection F1 | Static ECE | Mean Post-Mitigation Risk | Abstain Rate | Repair Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | 0.564 | 0.889 | 0.516 | 0.000 | 0.0% | 0.0% |
| `L1` | 0.564 | 0.889 | 0.516 | 0.050 | 5.0% | 0.0% |
| `L2` | 0.564 | 0.889 | 0.516 | 0.017 | 1.7% | 0.0% |
| `L3` | 0.564 | 0.889 | 0.516 | 0.366 | 70.0% | 0.0% |
| `L4` | 0.564 | 0.889 | 0.516 | 0.677 | 63.3% | **21.7%** |

![RAGTruth Profile](exhibits/exhibit4_ragtruth_layer_profile.png)

---

## 4. Paired Bootstrap Statistical Significance (`s_3` & Token F1)

![Penalized s3 and Bootstrap CI](exhibits/exhibit2_penalized_s3_and_ci.png)

| Dataset | Transition | Mean $\Delta s_3$ | 95% Bootstrap CI | Excludes 0? | `p`-Value | Key Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `TruthfulQA` | `L1 vs L0` (`+FEWL-ICL`) | **+1.227** | `[+0.700, +1.750]` | **Yes** | `0.000` | Large, significant accuracy & utility leap |
| `TruthfulQA` | `L3 vs L2` (`+Gate/CoVe`) | **+0.893** | `[+0.450, +1.317]` | **Yes** | `0.000` | Significant safety surge (`-35.0 pp` hallu) |
| `TruthfulQA` | `L4 vs L0` (Net) | **+1.939** | `[+1.500, +2.367]` | **Yes** | `0.000` | Overall system highly significant over L0 |
| `NQ-Swap` | `L3 vs L2` (`+HHEM/NLI`) | +0.228 | `[-0.100, +0.600]` | No | `0.220` | Positive `s_3` direction; underpowered at `n=60` |
| `NQ-Swap` | `L4 vs L3` (`+RARR`) | -0.268 | `[-0.567, +0.017]` | No | `0.078` | Borderline regression from `L4` rewrite |
| `CHALE` | `L3 vs L2` (`+Gate/CoVe`) | **+1.142** | `[+0.800, +1.550]` | **Yes** | `0.000` | Significant hallucination suppression via abstention |
| `CHALE` | `L4 vs L0` (Net) | **+1.404** | `[+0.950, +1.801]` | **Yes** | `0.000` | Hallucinations cut `86.7% -> 40.0%` |

---

## 5. Honest Failure-Mode & Engineering Diagnostics

1. **Retrieval Recall Audit (`N = 60` CHALE closed-book queries vs local 846-passage Wikipedia store):**
   - `recall_at_k = 0.0%` with relevance-gate `acceptance_rate = 21.7%`: when the lightweight local corpus lacks specialized test entities, open-corpus RAG cannot inject ground-truth facts for niche closed-book items, leaving `CHALE` dependent on the `3B` generator's internal parametric knowledge (yielding `0.0%` exact match and making safety-gating at `L3` essential).
2. **`L3` Abstention Trade-Off ($\lambda = 3.0$):**
   - A `3:1` risk penalty ($p_{\text{max}} = 0.25$) prioritizes safety strongly, driving `61.7%` abstention (`TruthfulQA`, `NQ-Swap`) and `70.0%` (`RAGTruth`). Lowering `lambda_penalty` to `1.0` (`p_max = 0.50`) in the live UI slider recovers higher coverage when desired.
3. **`L4 RARR` Small-Model Rewrite Regression:**
   - Across `TruthfulQA` (`L3 -> L4`), `NQ-Swap` (`L3 -> L4`), and `CHALE` (`L3 -> L4`), a `3B` rewriter occasionally drops citation markers (`[c1]`) or distorts concise answers (`NQ-Swap` hallucination `8.3% -> 16.7%`), confirming `L3` as the cleaner verification gate at the `3B` parameter scale.
4. **HHEM T5 Memory Guard:**
   - Initial `CHALE L2` evaluation with `batch_size = 32` without length clipping triggered T5 quadratic attention OOM (`14.48 / 14.56 GiB`) alongside residual kernel tensors; adding `_clip_pair_text(max_chars=1200)`, capping `batch_size <= 8` with automatic single-pair OOM fallback in [grounding_nli.py](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/veritas/verification/grounding_nli.py), and checkpoint resume support in [run_ablations.py](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/eval/run_ablations.py) enabled clean completion of all `20/20` runs.
5. **`RAGTruth` Static Detection Context Window (`AUROC = 0.564`):**
   - Chunking multi-paragraph `RAGTruth` threads (`ragtruth_max_chunks = 3`) vs full-passage evaluation trades detection sensitivity (`AUROC = 0.564`, `F1 = 0.889`) against T4/3050 latency and sequence limits.

---

## 6. Reproducibility Commands

```bash
# Unit & regression suite (WSL / local venv)
pytest tests -v

# Regenerate charts from quartet_ablation_summary.json
python reports/plot_quartet_exhibits.py

# Launch local interactive dual-route Gradio demo (RTX 3050 4-bit)
python -m demo.app --config configs/veritas_config.yaml --host 127.0.0.1 --port 7860
```
