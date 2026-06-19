"""SupportBot: ties Engram memory recall to Groq generation.

Per query: recall KB + customer memory -> ground Groq -> persist the turn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from support_bot.llm import GroqLLM
from support_bot.logging_setup import get_logger
from support_bot.memory import EngramStore, Recalled

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a helpful, concise customer-support assistant for an \
e-commerce company. Use the RETRIEVED KNOWLEDGE BASE entries (past resolved \
tickets) as your primary source of truth. If the customer has prior history, \
take it into account and acknowledge it naturally. If the knowledge base does \
not cover the question, say so honestly and offer to escalate to a human agent \
rather than inventing policy. Keep answers friendly, direct, and under ~120 \
words. Placeholders like {{Order Number}} are filled in by the system, so keep \
them as-is."""


@dataclass
class BotResponse:
    answer: str
    kb_hits: list[Recalled]
    customer_hits: list[Recalled]
    usage: dict[str, Any] = field(default_factory=dict)


class SupportBot:
    def __init__(self, store: EngramStore, llm: GroqLLM) -> None:
        self.store = store
        self.llm = llm

    @staticmethod
    def build_context(kb: list[Recalled], cust: list[Recalled]) -> str:
        parts: list[str] = []
        if kb:
            parts.append("RETRIEVED KNOWLEDGE BASE (similar past tickets):")
            parts += [f"[{i}] {m.content}" for i, m in enumerate(kb, 1)]
        else:
            parts.append("RETRIEVED KNOWLEDGE BASE: (no similar tickets found)")
        if cust:
            parts.append("\nTHIS CUSTOMER'S PRIOR HISTORY:")
            parts += [f"[{i}] {m.content}" for i, m in enumerate(cust, 1)]
        return "\n".join(parts)

    def answer(self, customer_id: str, message: str, *, remember: bool = True) -> BotResponse:
        kb_hits = self.store.recall_kb(message)
        customer_hits = self.store.recall_customer(customer_id, message)

        context = self.build_context(kb_hits, customer_hits)
        user_prompt = f"{context}\n\nCUSTOMER MESSAGE:\n{message}\n\nWrite the support reply now."
        answer, usage = self.llm.complete(SYSTEM_PROMPT, user_prompt)

        if remember:
            self.store.remember_turn(customer_id, message, answer)

        log.info("answered '%s' [%d KB + %d cust mems, %d tok]",
                 customer_id, len(kb_hits), len(customer_hits), usage["total_tokens"])
        return BotResponse(answer, kb_hits, customer_hits, usage)
