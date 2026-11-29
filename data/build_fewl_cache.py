"""Offline builder for FEWL KNN neighbor bank & 5-shot FEWL-ICL exemplar pool.

Operates strictly on train_pool splits so val and test sets have zero leakage.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from data.load_quartet import NormalizedExample, load_quartet_datasets
from veritas.config import load_config
from veritas.verification.fewl_verifier import FEWLCache


def build_offline_fewl_cache(
    cfg: Dict[str, Any],
    max_per_dataset: int = 200,
) -> FEWLCache:
    """Populate KNN reference bank and top-FEWL ICL exemplars from train_pool examples."""
    from sentence_transformers import SentenceTransformer

    ret_cfg = cfg.get("retrieval", {})
    fewl_cfg = cfg.get("fewl", {})
    dense_model = SentenceTransformer(
        ret_cfg.get("dense_model", "BAAI/bge-small-en-v1.5"),
        device=ret_cfg.get("device", "cpu"),
    )

    bundle = load_quartet_datasets(
        cfg,
        datasets_to_load=["truthfulqa", "chale"],
        limit_per_split=max_per_dataset,
    )

    pool_examples: List[NormalizedExample] = []
    for ds_name, splits in bundle.items():
        pool_examples.extend(splits.get("train_pool", []))

    questions: List[str] = []
    answers: List[str] = []
    for ex in pool_examples:
        if ex.gold_answers:
            questions.append(ex.query)
            answers.append(ex.gold_answers[0])

    if not questions:
        return FEWLCache()

    embeddings = np.asarray(
        dense_model.encode(questions, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    icl_pool: List[Dict[str, Any]] = []
    for q, a, emb in zip(questions[:150], answers[:150], embeddings[:150]):
        icl_pool.append({"question": q, "answer": a, "embedding": emb.tolist()})

    cache = FEWLCache(
        questions=questions,
        answers=answers,
        embeddings=embeddings,
        icl_pool=icl_pool,
    )
    cache_dir = fewl_cfg.get("cache_dir", "data/fewl_cache")
    cache.save(cache_dir)
    print(f"Saved FEWL cache with {len(questions)} KNN neighbors and {len(icl_pool)} ICL shots to {cache_dir}.")
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline FEWL KNN & ICL caches from train_pool.")
    parser.add_argument("--config", type=str, default="configs/veritas_config.yaml")
    parser.add_argument("--max-per-dataset", type=int, default=200)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_offline_fewl_cache(cfg, max_per_dataset=args.max_per_dataset)


if __name__ == "__main__":
    main()
