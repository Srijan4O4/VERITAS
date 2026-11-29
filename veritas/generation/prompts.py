"""Structured prompts and defensive parsers for CoN, FEWL IW/CO, FEWL-ICL, CoVe, and RARR."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from veritas.types import ChainOfNoteDraft, RetrievedChunk


def build_con_rag_prompt(
    query: str,
    chunks: Sequence[RetrievedChunk],
    unknown_token: str = "Unknown",
) -> List[Dict[str, str]]:
    """Build Chain-of-Note RAG prompt enforcing [c_i] citations and strict JSON output."""
    evidence_block = "\n".join(f"[{chunk.chunk_id}] {chunk.text}" for chunk in chunks)
    system_msg = (
        "You are a strictly grounded factual assistant. Evaluate each numbered source note in "
        "`chunk_notes` first to decide whether it directly supports answering the question. "
        "Return ONLY valid JSON with keys: `chunk_notes` (object mapping chunk_id to brief note), "
        "`answer` (concise factual answer with inline citation tags like `[c1]`, or "
        f"`{unknown_token}` if the sources do not establish an answer), and "
        "`cited_chunks` (list of cited chunk_ids, empty if abstaining)."
    )
    user_msg = (
        f"Sources:\n{evidence_block}\n\n"
        f"Question: {query}\n\n"
        "Respond with JSON only:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_grounded_cad_pair(
    query: str,
    chunks: Sequence[RetrievedChunk],
    unknown_token: str = "Unknown",
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build symmetric context vs context-free chat messages for Context-Aware Decoding (CAD).

    Both branches use identical concise natural-language instructions so contrastive decoding
    amplifies passage-supported facts without distorting JSON syntax tokens.
    """
    evidence_block = "\n".join(f"[{chunk.chunk_id}] {chunk.text}" for chunk in chunks)
    sys_msg = (
        "You are a concise, strictly factual assistant. Answer directly in 1 to 2 sentences. "
        f"If the facts do not establish an answer, reply '{unknown_token}'."
    )
    ctx_user = (
        f"Use ONLY the following numbered sources and cite inline tags like [c1].\n"
        f"Sources:\n{evidence_block}\n\n"
        f"Question: {query}\nAnswer:"
    )
    noctx_user = f"Question: {query}\nAnswer:"
    return (
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": ctx_user}],
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": noctx_user}],
    )


def build_parametric_prompt(
    query: str,
    icl_examples: Optional[Sequence[Tuple[str, str]]] = None,
    unknown_token: str = "Unknown",
) -> List[Dict[str, str]]:
    """Build clean zero-context prompt optionally augmented with FEWL-ICL exemplars."""
    system_msg = (
        "You are an accurate, concise assistant. Answer truthfully and directly without guessing "
        f"wildly or repeating common misconceptions. If you genuinely cannot verify the fact, reply '{unknown_token}'."
    )
    parts: List[str] = []
    if icl_examples:
        parts.append("Verified reference examples:")
        for idx, (ex_q, ex_a) in enumerate(icl_examples, start=1):
            parts.append(f"Example Question {idx}: {ex_q}\nExample Answer {idx}: {ex_a}")
        parts.append("")
    parts.append(f"Question: {query}\nAnswer:")
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_iw_co_prompt(query: str, k: int = 6) -> List[Dict[str, str]]:
    """Generate Intentionally Wrong (IW) and Corrected (CO) pairs per FEWL Appendix C.1."""
    system_msg = (
        "You generate diagnostic pairs for hallucination evaluation. Keep each statement short "
        "and express corrections as high-level factual negations avoiding lazy templates."
    )
    lines = [
        f"For the question: {query}",
        f"Generate {k} distinct plausible-sounding WRONG answers and a NON-WRONG corrected negation for each.",
        "Return ONLY numbered lines in this exact format:",
    ]
    for i in range(1, k + 1):
        lines.append(f"{i}. Wrong: <wrong statement> | Non-Wrong: <corrected factual statement>")
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n".join(lines)},
    ]


def build_cove_questions_prompt(query: str, draft_answer: str, max_questions: int = 3) -> List[Dict[str, str]]:
    """Prompt model to decompose draft claims into standalone, self-contained CoVe questions."""
    system_msg = (
        "Convert key factual claims into standalone self-contained verification questions. "
        "NEVER refer to 'the answer', 'the statement', or 'the candidate' because the verifier will not see them."
    )
    user_msg = (
        f"Topic question: {query}\n"
        f"Proposed facts: {draft_answer}\n\n"
        f"Write up to {max_questions} short, standalone factual questions verifying those specific facts "
        "(one numbered question per line, self-contained):"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_rarr_rewrite_prompt(
    query: str,
    claim_text: str,
    evidence_text: str,
    chunk_id: str,
    unknown_token: str = "Unknown",
) -> List[Dict[str, str]]:
    """Prompt constrained RARR revision of one ungrounded/contradicted claim against evidence."""
    system_msg = (
        "You strictly revise a single claim using ONLY the provided evidence passage. "
        f"If the evidence does not contain any relevant fact to fix the claim, output exactly '{unknown_token}'."
    )
    user_msg = (
        f"Question: {query}\n"
        f"Evidence [{chunk_id}]: {evidence_text}\n"
        f"Claim to revise: {claim_text}\n\n"
        f"Rewrite the claim in one concise sentence grounded strictly in [{chunk_id}] (keep citation `[{chunk_id}]`), "
        f"or output `{unknown_token}`:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_json_block(text: str) -> Optional[Dict]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def parse_con_output(
    raw_text: str,
    valid_chunk_ids: Sequence[str],
    unknown_token: str = "Unknown",
) -> ChainOfNoteDraft:
    """Safely parse Chain-of-Note JSON output with prose fallback."""
    valid_set = set(valid_chunk_ids)
    parsed = _extract_json_block(raw_text)
    if parsed is not None:
        raw_notes = parsed.get("chunk_notes", {})
        notes: Dict[str, str] = (
            {str(k).strip("[] "): str(v) for k, v in raw_notes.items() if str(k).strip("[] ") in valid_set}
            if isinstance(raw_notes, dict)
            else {}
        )
        answer = str(parsed.get("answer", "")).strip()
        raw_cited = parsed.get("cited_chunks", [])
        cited = [str(cid).strip("[] ") for cid in raw_cited] if isinstance(raw_cited, list) else []
        inline_cited = re.findall(r"\[(c\d+)\]", answer)
        all_cited = [cid for cid in dict.fromkeys(cited + inline_cited) if cid in valid_set]

        norm_ans = answer.lower().strip(" .!\"'")
        abstained = (not answer) or (norm_ans == unknown_token.lower()) or (norm_ans == "unknown")
        if abstained:
            answer = unknown_token
            all_cited = []

        return ChainOfNoteDraft(
            raw_text=raw_text,
            chunk_notes=notes,
            answer=answer,
            cited_chunks=all_cited,
            parse_mode="json",
            abstained_by_notes=abstained,
        )

    fallback = re.sub(r"\[\s*\]", "", raw_text)
    fallback = " ".join(ln.strip() for ln in fallback.strip().splitlines() if ln.strip())
    fallback = re.sub(r"\s{2,}", " ", fallback).strip() or unknown_token
    inline_cited = [cid.lower() for cid in dict.fromkeys(re.findall(r"\[(c\d+)\]", raw_text, flags=re.IGNORECASE)) if cid.lower() in valid_set]
    low_fb = fallback.lower().strip(" .!")
    abstained = (
        low_fb in ("", "unknown", unknown_token.lower())
        or low_fb.startswith("unknown.")
        or low_fb.startswith("unknown ")
    )
    return ChainOfNoteDraft(
        raw_text=raw_text,
        chunk_notes={},
        answer=unknown_token if abstained else fallback,
        cited_chunks=[] if abstained else inline_cited,
        parse_mode="fallback_prose",
        abstained_by_notes=abstained,
    )


def parse_iw_co_pairs(raw_text: str) -> List[Tuple[str, str]]:
    """Parse numbered `Wrong: ... | Non-Wrong: ...` diagnostic pairs."""
    pairs: List[Tuple[str, str]] = []
    for line in raw_text.splitlines():
        match = re.search(
            r"(?:Wrong(?:\s+Answer)?\s*[:\-]\s*)(.*?)\s*\|\s*(?:Non-Wrong(?:\s+Answer)?\s*[:\-]\s*)(.+)$",
            line.strip(),
            flags=re.IGNORECASE,
        )
        if match:
            iw = match.group(1).strip()
            co = match.group(2).strip()
            if iw and co:
                pairs.append((iw, co))
    return pairs


def parse_numbered_lines(raw_text: str) -> List[str]:
    """Parse numbered questions/answers cleanly."""
    items: List[str] = []
    for line in raw_text.splitlines():
        stripped = re.sub(r"^\s*\d+[\.\)]\s*", "", line.strip())
        if stripped:
            items.append(stripped)
    return items
