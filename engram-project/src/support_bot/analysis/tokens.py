"""Token counting.

Uses tiktoken's `cl100k_base` as a tokenizer-agnostic proxy. The absolute
counts differ slightly from Llama's tokenizer, but the *ratio* between two
texts (which is what the Engram-vs-VDB comparison reports) is stable.
"""
from __future__ import annotations

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text or ""))


def count_many(texts: list[str]) -> int:
    return sum(count_tokens(t) for t in texts)
