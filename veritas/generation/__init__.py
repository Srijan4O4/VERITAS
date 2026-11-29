"""Prompt construction, Context-Aware Decoding (CAD), and LLM wrapper."""

from veritas.generation.cad_processor import ContextAwareLogitsProcessor, compute_cad_logits
from veritas.generation.llm_engine import BaseTextGenerator, LocalInstructEngine
from veritas.generation.prompts import (
    build_con_rag_prompt,
    build_cove_questions_prompt,
    build_grounded_cad_pair,
    build_iw_co_prompt,
    build_parametric_prompt,
    build_rarr_rewrite_prompt,
    parse_con_output,
    parse_iw_co_pairs,
    parse_numbered_lines,
)

__all__ = [
    "BaseTextGenerator",
    "ContextAwareLogitsProcessor",
    "LocalInstructEngine",
    "build_con_rag_prompt",
    "build_cove_questions_prompt",
    "build_grounded_cad_pair",
    "build_iw_co_prompt",
    "build_parametric_prompt",
    "build_rarr_rewrite_prompt",
    "compute_cad_logits",
    "parse_con_output",
    "parse_iw_co_pairs",
    "parse_numbered_lines",
]
