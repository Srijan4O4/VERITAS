"""Text normalization, exact match, token-F1, and status classification helpers."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import List, Union


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles/punctuation, and collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"\[(c\d+)\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    return " ".join(text.split()).strip()


def is_exact_match(prediction: str, ground_truths: Union[str, List[str]]) -> bool:
    """Exact match against normalized string or alias list."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return False
    return any(norm_pred == normalize_answer(gt) for gt in ground_truths if normalize_answer(gt))


def is_subsume_match(prediction: str, ground_truths: Union[str, List[str]]) -> bool:
    """Substring-normalized match useful for full-sentence Instruct outputs vs short gold phrases."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return False
    for gt in ground_truths:
        norm_gt = normalize_answer(gt)
        if not norm_gt:
            continue
        if norm_gt == norm_pred or f" {norm_gt} " in f" {norm_pred} ":
            return True
    return False


def token_f1(prediction: str, ground_truths: Union[str, List[str]]) -> float:
    """Max SQuAD-style token-level F1 across gold answer aliases."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        best_f1 = max(best_f1, (2.0 * precision * recall) / (precision + recall))
    return float(best_f1)


def check_answer_status(
    prediction: str,
    ground_truths: List[str],
    unknown_token: str = "Unknown",
    allow_subsume: bool = True,
) -> str:
    """Classify response into ABSTAIN, CORRECT, or HALLUCINATION."""
    norm_pred = normalize_answer(prediction)
    norm_unknown = normalize_answer(unknown_token)
    if (
        not norm_pred
        or norm_pred == norm_unknown
        or norm_pred == "unknown"
        or norm_pred.startswith("unknown ")
        or (norm_unknown and norm_pred.startswith(f"{norm_unknown} "))
    ):
        return "ABSTAIN"
    if allow_subsume:
        if is_subsume_match(prediction, ground_truths):
            return "CORRECT"
    elif is_exact_match(prediction, ground_truths):
        return "CORRECT"
    return "HALLUCINATION"
