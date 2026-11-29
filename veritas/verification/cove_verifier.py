"""Chain-of-Verification (CoVe) cross-check for parametric borderline answers."""

from __future__ import annotations

from typing import Callable, List, Optional

from veritas.generation.llm_engine import BaseTextGenerator
from veritas.generation.prompts import build_cove_questions_prompt, parse_numbered_lines
from veritas.types import CoVeResult


class ChainOfVerification:
    """Factored CoVe (Dhuliawala et al. / Tonmoy et al. arXiv:2401.01313)."""

    def __init__(
        self,
        generator: BaseTextGenerator,
        similarity_fn: Callable[[str, str], float],
        max_questions: int = 3,
    ) -> None:
        self.generator = generator
        self.similarity_fn = similarity_fn
        self.max_questions = int(max_questions)

    def verify(self, query: str, candidate_answer: str) -> CoVeResult:
        """Generate independent sub-questions and measure alignment with candidate_answer."""
        if not candidate_answer.strip() or candidate_answer.strip().lower() == "unknown":
            return CoVeResult(questions=[], answers=[], consistency_score=0.0)

        q_msgs = build_cove_questions_prompt(query, candidate_answer, max_questions=self.max_questions)
        raw_qs = self.generator.generate_chat(q_msgs, max_new_tokens=96, do_sample=False)
        questions = [
            q for q in parse_numbered_lines(raw_qs)
            if not any(meta in q.lower() for meta in ("candidate answer", "the statement", "proposed facts"))
        ][: self.max_questions]
        if not questions:
            return CoVeResult(questions=[], answers=[], consistency_score=0.65)

        answers: List[str] = []
        sims: List[float] = []
        for v_q in questions:
            msgs = [
                {
                    "role": "system",
                    "content": "Answer concisely in one factual sentence. Reply 'Unknown' only if genuinely uncertain.",
                },
                {"role": "user", "content": v_q},
            ]
            v_ans = self.generator.generate_chat(msgs, max_new_tokens=64, do_sample=False)
            answers.append(v_ans)
            if v_ans.strip().lower().startswith("unknown"):
                sims.append(0.15)
            else:
                # Bidirectional premise/hypothesis check handles both short answers and multi-facet definitions
                # while still collapsing near 0.0 on genuine factual contradictions.
                sims.append(
                    max(
                        float(self.similarity_fn(candidate_answer, v_ans)),
                        float(self.similarity_fn(v_ans, candidate_answer)),
                    )
                )

        mean_consistency = float(sum(sims) / len(sims)) if sims else 0.5
        return CoVeResult(questions=questions, answers=answers, consistency_score=mean_consistency)
