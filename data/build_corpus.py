"""Build clean encyclopedic open-domain corpus from NQ-Swap org_context & RAGTruth contexts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from data.load_quartet import load_quartet_datasets
from veritas.config import load_config


def build_clean_corpus(cfg: Dict[str, Any], max_passages: int = 1500) -> Path:
    """Deduplicate real multi-sentence passages and compute dense BGE embeddings."""
    from sentence_transformers import SentenceTransformer

    ret_cfg = cfg.get("retrieval", {})
    corpus_path = Path(ret_cfg.get("corpus_path", "data/corpus/wikipedia_passages.jsonl"))
    emb_path = Path(ret_cfg.get("dense_embeddings_path", "data/corpus/passage_embeddings.npy"))
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = load_quartet_datasets(cfg, datasets_to_load=["nq_swap", "ragtruth"], limit_per_split=400)
    seen_texts = set()
    passages: List[Dict[str, Any]] = []

    for split_name in ("train_pool", "val"):
        for ex in bundle["nq_swap"].get(split_name, []):
            org_ctx = str(ex.metadata.get("org_context", "")).strip()
            if org_ctx and org_ctx not in seen_texts:
                seen_texts.add(org_ctx)
                passages.append({"id": f"nq_{len(passages)}", "title": ex.query, "text": org_ctx})
        for ex in bundle["ragtruth"].get(split_name, []):
            for chunk in ex.context_chunks:
                txt = chunk.strip()
                if txt and txt not in seen_texts:
                    seen_texts.add(txt)
                    passages.append({"id": f"rt_{len(passages)}", "title": ex.query[:80], "text": txt})
            if len(passages) >= max_passages:
                break
        if len(passages) >= max_passages:
            break

    passages = passages[:max_passages]
    with corpus_path.open("w", encoding="utf-8") as handle:
        for row in passages:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if passages:
        dense_model = SentenceTransformer(
            ret_cfg.get("dense_model", "BAAI/bge-small-en-v1.5"),
            device=ret_cfg.get("device", "cpu"),
        )
        embs = np.asarray(
            dense_model.encode([p["text"] for p in passages], normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        np.save(emb_path, embs)

    print(f"Built clean open corpus with {len(passages)} real passages at {corpus_path}.")
    return corpus_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean open corpus & BGE embeddings.")
    parser.add_argument("--config", type=str, default="configs/veritas_config.yaml")
    parser.add_argument("--max-passages", type=int, default=1500)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_clean_corpus(cfg, max_passages=args.max_passages)


if __name__ == "__main__":
    main()
