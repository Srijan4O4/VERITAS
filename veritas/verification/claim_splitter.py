"""Atomic sentence/claim decomposition preserving inline [c_i] chunk citations."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from veritas.types import AtomicClaim


_CITATION_PATTERN = re.compile(r"\[(c\d+)\]", flags=re.IGNORECASE)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n+")


def split_into_atomic_claims(
    text: str,
    valid_chunk_ids: Optional[Sequence[str]] = None,
) -> List[AtomicClaim]:
    """Decompose an answer into atomic factual claims while tracking cited [c_i] tags."""
    raw = (text or "").strip()
    if not raw:
        return []

    valid_set = set(valid_chunk_ids) if valid_chunk_ids is not None else None
    fragments = [frag.strip() for frag in _SENTENCE_SPLIT_PATTERN.split(raw) if frag and frag.strip()]

    claims: List[AtomicClaim] = []
    for idx, frag in enumerate(fragments):
        cited = [m.lower() for m in _CITATION_PATTERN.findall(frag)]
        if valid_set is not None:
            cited = [cid for cid in cited if cid in valid_set]
        # Deduplicate while preserving order.
        cited = list(dict.fromkeys(cited))

        clean = _CITATION_PATTERN.sub("", frag)
        clean = re.sub(r"\s+([.,!?;:])", r"\1", clean)
        clean = re.sub(r"\s{2,}", " ", clean).strip()
        if not clean or not re.search(r"[A-Za-z0-9]", clean):
            continue

        claims.append(
            AtomicClaim(
                claim_id=len(claims),
                raw_sentence=frag,
                clean_text=clean,
                cited_chunk_ids=cited,
            )
        )
    return claims
