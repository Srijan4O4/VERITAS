"""Context-Aware Decoding (CAD) logits processor per Shi et al. (arXiv:2305.14739 / arXiv:2401.01313)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor


def compute_cad_logits(
    ctx_scores: torch.Tensor,
    noctx_scores: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Compute (1 + alpha) * log p(y | c, x) - alpha * log p(y | x).

    When alpha == 0, returns log_softmax(ctx_scores), matching standard decoding ordering identically.
    """
    log_p_ctx = F.log_softmax(ctx_scores.float(), dim=-1)
    if alpha == 0.0:
        return log_p_ctx
    log_p_noctx = F.log_softmax(noctx_scores.float(), dim=-1)
    contrasted = (1.0 + float(alpha)) * log_p_ctx - float(alpha) * log_p_noctx
    return contrasted.to(dtype=ctx_scores.dtype)


class ContextAwareLogitsProcessor(LogitsProcessor):
    """Synchronized 2-row CAD processor.

    Expects batch index 0 to correspond to contextual prompt (c + x)
    and batch index 1 to correspond to unconditioned prompt (x only).
    Broadcasts identical contrasted logits across both rows so greedy decoding selects
    synchronized tokens at every step.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if alpha < 0.0:
            raise ValueError(f"CAD alpha must be non-negative, got {alpha}")
        self.alpha = float(alpha)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[0] != 2:
            raise ValueError(
                f"ContextAwareLogitsProcessor requires synchronized 2-row batch [ctx, noctx], got shape {tuple(scores.shape)}"
            )
        contrasted = compute_cad_logits(scores[0:1], scores[1:2], alpha=self.alpha)
        return torch.cat([contrasted, contrasted], dim=0)
