"""A naive 'conventional vector DB' baseline.

A traditional RAG stack stores raw document chunks and, at query time, returns
those full chunks to stuff into the LLM prompt. We model that with BM25 over
the 200 raw tickets. The retrieval algorithm is secondary; the point is the
*granularity* of what gets injected — whole raw tickets vs Engram's distilled
facts. (A real vector DB would return chunks of comparable size.)
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from support_bot.data import Ticket
from support_bot.logging_setup import get_logger

log = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class RawChunkVDB:
    """Stores raw ticket documents and retrieves the top-k full chunks."""

    def __init__(self, tickets: list[Ticket]) -> None:
        self.docs = [t.as_document() for t in tickets]
        self._bm25 = BM25Okapi([_tok(d) for d in self.docs])
        log.debug("indexed %d raw ticket chunks for baseline", len(self.docs))

    def retrieve(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(_tok(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k]]
