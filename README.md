# VERITAS: Dual-Route Hallucination Mitigation & Attribution Pipeline

A modular, locally runnable research framework for hallucination detection, grounded decoding, and targeted repair on instruction-tuned small language models (`Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4).

## Architecture Overview

VERITAS dynamically separates incoming queries via a **Cross-Encoder Relevance Gate**:

1. **RAG Grounding Route** *(when context is supplied or retrieved chunks pass `tau_rel`)*:
   - **Pre-Generation**: Hybrid BM25 + dense (`BAAI/bge-small-en-v1.5`) + cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) with **Chain-of-Note (`CoN`)** & strict `[c_i]` citation schema.
   - **Decoding**: **Context-Aware Decoding (`CAD`)** contrasting contextual vs. unconditioned next-token log-probabilities to overcome pretraining prior leakage (`NQ-Swap`).
   - **Verification**: Atomic claim decomposition scored orthogonally with **Vectara HHEM-2.1-Open** (`vectara/hallucination_evaluation_model`) + **DeBERTa-v3 NLI** (`cross-encoder/nli-deberta-v3-small`).
   - **Repair**: **RARR** surgical span revision/pruning of contradicted claims before resorting to calibrated `"Unknown"` abstention at break-even threshold $1/(1+\lambda)$.

2. **Parametric / Reference-Free Route** *(when retrieval finds only noise or no context exists — e.g., conceptual questions, misconceptions)*:
   - **No Retrieval Poisoning**: Clean zero-context chat prompt + optional 5-shot **`FEWL-ICL`** exemplar injection.
   - **Verification**: Diversified single-LLM candidate pool (`FEWL §4.1`) weighted via **Intentionally Wrong (`IW`) vs. Corrected (`CO`)** expertise discrepancy + **$K$-NN Laziness Penalty** (via `HHEM-2.1-Open`), cross-checked with factored **Chain-of-Verification (`CoVe`)** on borderline claims.

## Project Layout

- `configs/` — YAML configuration and held-out validation thresholds.
- `veritas/` — Core pipeline (`retrieval/`, `generation/`, `verification/`, `repair/`, `controller.py`).
- `data/` — Unified quartet dataset loaders (`TruthfulQA`, `RAGTruth`, `NQ-Swap`, `CHALE`) and offline `FEWL` KNN/ICL cache builder.
- `eval/` — Bootstrap significance tests, quartet metrics, validation calibration, and `L0 -> L4` layered ablation runner.
- `demo/` — Interactive Gradio comparison UI with per-claim entailment heatmaps.
- `tests/` — Deterministic unit tests using lightweight stubs cleanly decoupled from GPU downloads.

## Quickstart

```powershell
# 1. Install dependencies (reusing existing PyTorch CUDA env)
pip install -e .

# 2. Run offline unit tests
pytest tests -v

# 3. Build offline FEWL KNN / IW-CO cache on train splits
python -m data.build_fewl_cache --config configs/veritas_config.yaml --max-per-dataset 200

# 4. Calibrate thresholds on real held-out validation splits
python -m eval.calibrate_thresholds --config configs/veritas_config.yaml --val-limit 100

# 5. Run L0 -> L4 layered ablations on held-out test quartet
python -m eval.run_ablations --config configs/veritas_config.yaml --test-limit 200

# 6. Launch Gradio interactive demo
python -m demo.app --config configs/veritas_config.yaml
```
