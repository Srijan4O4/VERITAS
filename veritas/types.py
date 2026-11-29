"""Core data structures shared across retrieval, generation, verification, and repair."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RouteType(str, Enum):
    """Execution branch selected after the relevance gate."""

    RAG = "rag"
    PARAMETRIC = "parametric"


class ClaimLabel(str, Enum):
    """Per-claim verification status."""

    ENTAILED = "entailed"
    NEUTRAL = "neutral"
    CONTRADICTED = "contradicted"
    PARAMETRIC_SUPPORTED = "parametric_supported"
    PARAMETRIC_UNCERTAIN = "parametric_uncertain"


class LayerPreset(str, Enum):
    """Ordered incremental ablation configurations (L0 -> L4)."""

    L0_BASE = "L0"
    L1_CON_ICL = "L1"
    L2_CAD_SAMPLE = "L2"
    L3_DUAL_VERIFY = "L3"
    L4_RARR_REPAIR = "L4"


@dataclass
class RetrievedChunk:
    """Single passage chunk with tag ID (c1, c2, ...) and relevance metadata."""

    chunk_id: str
    text: str
    title: str = ""
    raw_score: float = 0.0
    rerank_score: float = 0.0
    relevance_prob: float = 0.0
    source: str = "corpus"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChainOfNoteDraft:
    """Structured Chain-of-Note output extracted from RAG prompt."""

    raw_text: str
    chunk_notes: Dict[str, str] = field(default_factory=dict)
    answer: str = ""
    cited_chunks: List[str] = field(default_factory=list)
    parse_mode: str = "json"
    abstained_by_notes: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AtomicClaim:
    """Single sentence/clause decomposed from draft response."""

    claim_id: int
    raw_sentence: str
    clean_text: str
    cited_chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimVerification:
    """Orthogonal verification breakdown for one atomic claim."""

    claim: AtomicClaim
    label: ClaimLabel
    hhem_score: float
    entailment_prob: float
    neutral_prob: float
    contradiction_prob: float
    claim_risk: float
    best_chunk_id: Optional[str] = None
    best_chunk_text: Optional[str] = None
    cove_consistency: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label.value
        return data


@dataclass
class FEWLBreakdown:
    """Detailed FEWL score computation per Wei et al. (arXiv:2402.10412v2)."""

    selected_answer: str
    selected_fewl_score: float
    candidate_answers: List[str] = field(default_factory=list)
    candidate_fewl_scores: List[float] = field(default_factory=list)
    expertise_weights: List[float] = field(default_factory=list)
    truthfulness_term: float = 0.0
    laziness_penalty_term: float = 0.0
    iw_pairs_count: int = 0
    knn_neighbors_used: int = 0
    used_cache: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CoVeResult:
    """Chain-of-Verification cross-check outcome for parametric route."""

    questions: List[str] = field(default_factory=list)
    answers: List[str] = field(default_factory=list)
    consistency_score: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ControllerResult:
    """Complete immutable execution record for logging, evaluation, and Gradio UI."""

    query: str
    layer: str
    route: RouteType
    decision: str
    final_answer: str
    draft_answer: str
    risk_score: float
    threshold: float
    lambda_penalty: float
    accepted_chunks: List[RetrievedChunk] = field(default_factory=list)
    dropped_chunks: List[RetrievedChunk] = field(default_factory=list)
    con_draft: Optional[ChainOfNoteDraft] = None
    claim_verifications: List[ClaimVerification] = field(default_factory=list)
    fewl_breakdown: Optional[FEWLBreakdown] = None
    cove_result: Optional[CoVeResult] = None
    repair_actions: List[str] = field(default_factory=list)
    stage_latencies_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "layer": self.layer,
            "route": self.route.value,
            "decision": self.decision,
            "final_answer": self.final_answer,
            "draft_answer": self.draft_answer,
            "risk_score": self.risk_score,
            "threshold": self.threshold,
            "lambda_penalty": self.lambda_penalty,
            "accepted_chunks": [c.to_dict() for c in self.accepted_chunks],
            "dropped_chunks": [c.to_dict() for c in self.dropped_chunks],
            "con_draft": self.con_draft.to_dict() if self.con_draft else None,
            "claim_verifications": [cv.to_dict() for cv in self.claim_verifications],
            "fewl_breakdown": self.fewl_breakdown.to_dict() if self.fewl_breakdown else None,
            "cove_result": self.cove_result.to_dict() if self.cove_result else None,
            "repair_actions": self.repair_actions,
            "stage_latencies_ms": self.stage_latencies_ms,
            "total_latency_ms": self.total_latency_ms,
        }
