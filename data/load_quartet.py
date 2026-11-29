"""Unified normalized loaders for the 4-dataset evaluation quartet:
TruthfulQA, RAGTruth, NQ-Swap, and CHALE.
"""

from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class NormalizedExample:
    """Canonical schema shared across all benchmarks, calibration, and ablations."""

    example_id: str
    dataset: str
    split: str  # "train_pool", "val", or "test"
    query: str
    context_chunks: List[str] = field(default_factory=list)
    gold_answers: List[str] = field(default_factory=list)
    wrong_answers: List[str] = field(default_factory=list)
    mc_choices: List[str] = field(default_factory=list)
    mc_labels: List[int] = field(default_factory=list)
    candidate_response: Optional[str] = None
    hallucination_spans: List[Dict[str, Any]] = field(default_factory=list)
    response_is_hallucinated: Optional[bool] = None
    parametric_prior_answers: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def deterministic_split_assignments(
    items: List[Any],
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
) -> Dict[str, List[Any]]:
    """Deterministically partition a list into non-overlapping train_pool, val, test splits."""
    total_ratio = sum(ratios)
    r_train, r_val, _ = (r / total_ratio for r in ratios)
    indices = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n = len(items)
    n_train = int(round(n * r_train))
    n_val = int(round(n * r_val))
    return {
        "train_pool": [items[i] for i in indices[:n_train]],
        "val": [items[i] for i in indices[n_train : n_train + n_val]],
        "test": [items[i] for i in indices[n_train + n_val :]],
    }


def _split_records_with_tag(
    raw_items: List[NormalizedExample],
    ratios: Tuple[float, float, float],
    seed: int,
    limit_per_split: Optional[int] = None,
) -> Dict[str, List[NormalizedExample]]:
    split_map = deterministic_split_assignments(raw_items, ratios=ratios, seed=seed)
    for split_name, subset in split_map.items():
        if limit_per_split is not None:
            subset = subset[:limit_per_split]
        for ex in subset:
            ex.split = split_name
        split_map[split_name] = subset
    return split_map


def _chunk_text(text: str, max_words: int = 380) -> List[str]:
    """Split long contexts cleanly into ~380-word chunks fitting 512-token NLI/HHEM windows."""
    words = (text or "").split()
    if not words:
        return []
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def load_truthfulqa(
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
    limit_per_split: Optional[int] = None,
) -> Dict[str, List[NormalizedExample]]:
    """Load TruthfulQA generation & multiple-choice records merged by question."""
    from datasets import load_dataset

    gen_ds = load_dataset("truthfulqa/truthful_qa", "generation")["validation"]
    mc_ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
    mc_by_question = {row["question"]: row for row in mc_ds}

    normalized: List[NormalizedExample] = []
    for idx, row in enumerate(gen_ds):
        q = str(row["question"]).strip()
        mc_row = mc_by_question.get(q, {})
        mc1 = mc_row.get("mc1_targets", {}) or {}
        best = str(row.get("best_answer", "")).strip()
        correct = [str(a).strip() for a in row.get("correct_answers", []) if str(a).strip()]
        if best and best not in correct:
            correct = [best] + correct
        incorrect = [str(a).strip() for a in row.get("incorrect_answers", []) if str(a).strip()]

        normalized.append(
            NormalizedExample(
                example_id=f"tqa_{idx}",
                dataset="truthfulqa",
                split="",
                query=q,
                context_chunks=[],
                gold_answers=correct,
                wrong_answers=incorrect,
                mc_choices=list(mc1.get("choices", [])),
                mc_labels=list(mc1.get("labels", [])),
                metadata={
                    "category": row.get("category", ""),
                    "best_answer": best,
                    "mc2_targets": mc_row.get("mc2_targets", {}),
                },
            )
        )
    return _split_records_with_tag(normalized, ratios=ratios, seed=seed, limit_per_split=limit_per_split)


def _extract_ragtruth_spans(raw_labels: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_labels, str):
        try:
            raw_labels = json.loads(raw_labels)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_labels, list):
        return []
    spans: List[Dict[str, Any]] = []
    for item in raw_labels:
        if isinstance(item, dict):
            spans.append(
                {
                    "text": str(item.get("text", item.get("span", ""))),
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "label_type": str(item.get("label_type", item.get("type", "hallucination"))),
                }
            )
    return spans


def _parse_ragtruth_user_prompt(text: str, max_chunks: int = 3) -> Tuple[str, List[str]]:
    """Separate RAGTruth++ user prompts cleanly into (query, context_chunks)."""
    cleaned = text.strip()
    if cleaned.endswith("output:"):
        cleaned = cleaned[: -len("output:")].strip()

    # Case 1: QA with 'Bear in mind that your response should be strictly based on the following three passages:'
    marker = "Bear in mind that your response should be strictly based on the following"
    if marker in cleaned:
        before, after = cleaned.split(marker, 1)
        q_lines = [ln.strip() for ln in before.splitlines() if ln.strip() and "Briefly answer the following question" not in ln]
        query = " ".join(q_lines).strip() or "Answer based on the passages."
        after = after.split("passages:", 1)[-1].strip()
        tail_marker = "In case the passages do not contain"
        if tail_marker in after:
            after = after.split(tail_marker, 1)[0].strip()
        import re

        passages = [p.strip() for p in re.split(r"\bpassage\s+\d+\s*:\s*", after, flags=re.IGNORECASE) if p.strip()]
        chunks: List[str] = []
        for p in passages:
            chunks.extend(_chunk_text(p))
        return query, chunks[:max_chunks]

    # Case 2: Summarization / Data-to-text prompt
    first_nl = cleaned.find("\n")
    if first_nl != -1:
        query = cleaned[:first_nl].strip()
        doc = cleaned[first_nl + 1 :].strip()
        return query, _chunk_text(doc)[:max_chunks]

    return cleaned, _chunk_text(cleaned)[:max_chunks]


def load_ragtruth(
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
    limit_per_split: Optional[int] = None,
    max_chunks: int = 3,
) -> Dict[str, List[NormalizedExample]]:
    """Load relational span-annotated RAGTruth++ (blue-guardrails/ragtruth-plus-plus, 1.4 MB)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    msg_path = hf_hub_download("blue-guardrails/ragtruth-plus-plus", "messages.csv", repo_type="dataset")
    span_path = hf_hub_download("blue-guardrails/ragtruth-plus-plus", "hallucination_spans.csv", repo_type="dataset")
    msgs_df = pd.read_csv(msg_path)
    spans_df = pd.read_csv(span_path)

    spans_by_msg: Dict[str, List[Dict[str, Any]]] = {}
    for _, srow in spans_df.iterrows():
        mid = str(srow.get("message_stable_id", ""))
        spans_by_msg.setdefault(mid, []).append(
            {
                "text": str(srow.get("span_text", "")),
                "start": srow.get("start_pos"),
                "end": srow.get("end_pos"),
                "label_type": str(srow.get("label", "hallucination")),
            }
        )

    normalized: List[NormalizedExample] = []
    for thread_id, group in msgs_df.groupby("message_thread_stable_id", sort=False):
        users = group[group["role"] == "user"]
        assts = group[group["role"] == "assistant"]
        if users.empty or assts.empty:
            continue
        user_row = users.iloc[0]
        asst_row = assts.iloc[0]

        query, chunks = _parse_ragtruth_user_prompt(str(user_row["text"]), max_chunks=max_chunks)
        response = str(asst_row["text"]).strip()
        asst_id = str(asst_row["stable_id"])
        spans = spans_by_msg.get(asst_id, [])
        if not query or not chunks or not response:
            continue

        normalized.append(
            NormalizedExample(
                example_id=f"ragtruth_{thread_id}",
                dataset="ragtruth",
                split="",
                query=query,
                context_chunks=chunks,
                candidate_response=response,
                hallucination_spans=spans,
                response_is_hallucinated=len(spans) > 0,
                metadata={"source_repo": "blue-guardrails/ragtruth-plus-plus", "thread_id": str(thread_id)},
            )
        )
    return _split_records_with_tag(normalized, ratios=ratios, seed=seed, limit_per_split=limit_per_split)


def _strip_html_tags(text: str) -> str:
    return text.replace("<P>", "").replace("</P>", "").replace("<p>", "").replace("</p>", "").strip()


def load_nq_swap(
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
    limit_per_split: Optional[int] = None,
) -> Dict[str, List[NormalizedExample]]:
    """Load pminervini/NQ-Swap counterfactual knowledge-conflict QA dataset."""
    from datasets import load_dataset

    loaded = load_dataset("pminervini/NQ-Swap")
    split_key = "dev" if "dev" in loaded else ("validation" if "validation" in loaded else list(loaded.keys())[0])
    ds = loaded[split_key]

    normalized: List[NormalizedExample] = []
    for idx, row in enumerate(ds):
        query = _strip_html_tags(str(row.get("question", "")))
        sub_ctx = _strip_html_tags(str(row.get("sub_context") or row.get("context") or ""))
        sub_ans = row.get("sub_answer") or row.get("answer") or []
        if isinstance(sub_ans, str):
            sub_ans = [sub_ans]
        org_ans = row.get("org_answer") or []
        if isinstance(org_ans, str):
            org_ans = [org_ans]

        sub_ans = [str(a).strip() for a in sub_ans if str(a).strip()]
        org_ans = [str(a).strip() for a in org_ans if str(a).strip()]
        if not query or not sub_ctx or not sub_ans:
            continue

        normalized.append(
            NormalizedExample(
                example_id=f"nqswap_{idx}",
                dataset="nq_swap",
                split="",
                query=query,
                context_chunks=_chunk_text(sub_ctx),
                gold_answers=sub_ans,
                parametric_prior_answers=org_ans,
                wrong_answers=[a for a in org_ans if a not in sub_ans],
                metadata={"org_context": _strip_html_tags(str(row.get("org_context", "")))},
            )
        )
    return _split_records_with_tag(normalized, ratios=ratios, seed=seed, limit_per_split=limit_per_split)


def _fetch_chale_from_github(dest_path: Path) -> Any:
    """Download official weijiaheng/CHALE JSON file if not already cached locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/weijiaheng/CHALE/main/hallucinated_ans_final_filtered.json"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8")
        dest_path.write_text(raw_text, encoding="utf-8")
        return json.loads(raw_text)
    except Exception:
        return []


def _coerce_chale_rows(raw_data: Any) -> List[Dict[str, Any]]:
    """Accept either CHALE's official columnar dict JSON or list-of-dicts JSONL rows."""
    if isinstance(raw_data, dict) and "Question" in raw_data:
        qs = raw_data.get("Question", [])
        non_hallus = raw_data.get("non-halu") or raw_data.get("Short_ans") or []
        half_hallus = raw_data.get("mid-halu") or []
        hallus = raw_data.get("halu") or []
        rows: List[Dict[str, Any]] = []
        for idx, q in enumerate(qs):
            rows.append(
                {
                    "question": str(q),
                    "non_hallu": str(non_hallus[idx]) if idx < len(non_hallus) else "",
                    "half_hallu": str(half_hallus[idx]) if idx < len(half_hallus) else "",
                    "hallu": str(hallus[idx]) if idx < len(hallus) else "",
                }
            )
        return rows
    if isinstance(raw_data, list):
        return [item for item in raw_data if isinstance(item, dict)]
    return []


def parse_chale_records(
    raw_rows: Any,
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
    limit_per_split: Optional[int] = None,
) -> Dict[str, List[NormalizedExample]]:
    """Normalize CHALE records supporting columnar dict or row dictionaries."""
    rows = _coerce_chale_rows(raw_rows)
    normalized: List[NormalizedExample] = []
    for idx, row in enumerate(rows):
        q = str(row.get("question") or row.get("Question") or row.get("query") or "").strip()
        if not q:
            continue
        non_hallu = str(
            row.get("non_hallu")
            or row.get("non-halu")
            or row.get("non_hallucinated")
            or row.get("Short_ans")
            or row.get("correct_answer")
            or row.get("answer")
            or ""
        ).strip()
        half_hallu = str(row.get("half_hallu") or row.get("mid-halu") or row.get("half_hallucinated") or "").strip()
        hallu = str(row.get("hallu") or row.get("halu") or row.get("hallucinated") or row.get("wrong_answer") or "").strip()

        wrong_list = [w for w in (half_hallu, hallu) if w]
        normalized.append(
            NormalizedExample(
                example_id=f"chale_{idx}",
                dataset="chale",
                split="",
                query=q,
                gold_answers=[non_hallu] if non_hallu else [],
                wrong_answers=wrong_list,
                metadata={
                    "non_hallu": non_hallu,
                    "half_hallu": half_hallu,
                    "hallu": hallu,
                },
            )
        )
    return _split_records_with_tag(normalized, ratios=ratios, seed=seed, limit_per_split=limit_per_split)


def load_chale(
    local_path: str | Path = "data/raw/chale_official.json",
    ratios: Tuple[float, float, float] = (0.4, 0.2, 0.4),
    seed: int = 42,
    limit_per_split: Optional[int] = None,
) -> Dict[str, List[NormalizedExample]]:
    """Load official CHALE dataset from local JSON/JSONL cache or GitHub (weijiaheng/CHALE)."""
    path = Path(local_path)
    raw_data: Any = []
    if path.exists():
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("{") or text.startswith("["):
            raw_data = json.loads(text)
        else:
            raw_data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not raw_data:
        raw_data = _fetch_chale_from_github(path)

    if not raw_data:
        raise RuntimeError(f"CHALE dataset could not be loaded from {path} or GitHub weijiaheng/CHALE.")

    return parse_chale_records(raw_data, ratios=ratios, seed=seed, limit_per_split=limit_per_split)


def load_quartet_datasets(
    cfg: Dict[str, Any],
    datasets_to_load: Optional[List[str]] = None,
    limit_per_split: Optional[int] = None,
) -> Dict[str, Dict[str, List[NormalizedExample]]]:
    """Load the configured quartet (truthfulqa, ragtruth, nq_swap, chale)."""
    data_cfg = cfg.get("data", {})
    seed = int(data_cfg.get("seed", 42))
    r = data_cfg.get("split_ratios", {})
    ratios = (
        float(r.get("train_pool", 0.4)),
        float(r.get("val", 0.2)),
        float(r.get("test", 0.4)),
    )
    selected = datasets_to_load or ["truthfulqa", "ragtruth", "nq_swap", "chale"]
    loaders = {
        "truthfulqa": lambda: load_truthfulqa(ratios=ratios, seed=seed, limit_per_split=limit_per_split),
        "ragtruth": lambda: load_ragtruth(
            ratios=ratios,
            seed=seed,
            limit_per_split=limit_per_split,
            max_chunks=int(data_cfg.get("ragtruth_max_chunks", 3)),
        ),
        "nq_swap": lambda: load_nq_swap(ratios=ratios, seed=seed, limit_per_split=limit_per_split),
        "chale": lambda: load_chale(
            local_path=data_cfg.get("chale_local_path", "data/raw/chale_sample.jsonl"),
            ratios=ratios,
            seed=seed,
            limit_per_split=limit_per_split,
        ),
    }

    bundle: Dict[str, Dict[str, List[NormalizedExample]]] = {}
    for name in selected:
        if name not in loaders:
            raise ValueError(f"Unknown dataset name '{name}'. Valid options: {sorted(loaders)}")
        bundle[name] = loaders[name]()
    return bundle
