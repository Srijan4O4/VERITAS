"""Orthogonal dual-route verification components (claim splitting, HHEM/NLI, FEWL, CoVe)."""

from veritas.verification.claim_splitter import split_into_atomic_claims
from veritas.verification.cove_verifier import ChainOfVerification
from veritas.verification.fewl_verifier import (
    FEWLCache,
    FEWLVerifier,
    compute_expertise_weights,
    compute_fewl_total_variation_score,
    compute_laziness_penalty,
)
from veritas.verification.grounding_nli import HybridGroundingVerifier

__all__ = [
    "ChainOfVerification",
    "FEWLCache",
    "FEWLVerifier",
    "HybridGroundingVerifier",
    "compute_expertise_weights",
    "compute_fewl_total_variation_score",
    "compute_laziness_penalty",
    "split_into_atomic_claims",
]
