"""Tests for Context-Aware Decoding (CAD) mathematical formula & 2-row synchronization."""

import pytest
import torch

from veritas.generation.cad_processor import ContextAwareLogitsProcessor, compute_cad_logits


def test_cad_alpha_zero_preserves_context_ordering() -> None:
    ctx = torch.tensor([[1.0, 5.0, 2.0]], dtype=torch.float32)
    noctx = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float32)
    res = compute_cad_logits(ctx, noctx, alpha=0.0)
    assert int(torch.argmax(res, dim=-1).item()) == 1


def test_cad_positive_alpha_suppresses_parametric_prior_leakage() -> None:
    # Unconditioned prior prefers token 0 ("Spielberg"); context favors token 1 ("Jordan")
    ctx = torch.tensor([[4.0, 4.1, -5.0]], dtype=torch.float32)
    noctx = torch.tensor([[6.0, 0.0, -5.0]], dtype=torch.float32)
    cad_res = compute_cad_logits(ctx, noctx, alpha=1.0)
    assert int(torch.argmax(cad_res, dim=-1).item()) == 1


def test_cad_processor_broadcasts_synchronized_rows() -> None:
    proc = ContextAwareLogitsProcessor(alpha=0.5)
    scores = torch.tensor([[2.0, 3.0, 0.0], [5.0, 0.5, 0.0]], dtype=torch.float32)
    dummy_ids = torch.zeros((2, 4), dtype=torch.long)
    out = proc(dummy_ids, scores)
    assert out.shape == (2, 3)
    assert torch.allclose(out[0], out[1])

    with pytest.raises(ValueError):
        proc(dummy_ids[:1], scores[:1])
