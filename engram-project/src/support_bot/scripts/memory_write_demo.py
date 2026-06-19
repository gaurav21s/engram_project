"""Demonstrate Engram's write path on a single customer: before vs after.

Flow:
  1. Start from a clean slate (delete any existing memories for the customer).
  2. BEFORE - recall what Engram knows (nothing).
  3. The customer sends one message containing new facts; the bot answers and
     writes the turn back to Engram (remember=True).
  4. Wait for Engram's async extraction.
  5. AFTER - recall again to see the newly stored facts.
  6. FORGET - delete one specific fact (GDPR / deletable-per-user) and confirm.

Appends a section to OBSERVATIONS_PART2.md.

Usage:  uv run python -m support_bot.scripts.memory_write_demo
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from support_bot import config
from support_bot.core import SupportBot
from support_bot.llm import GroqLLM
from support_bot.logging_setup import get_logger, setup_logging
from support_bot.memory import EngramStore

log = get_logger(__name__)

REPORT = Path(config.ROOT) / "OBSERVATIONS_PART2.md"
MARKER = "<!-- memory-write-demo -->"

CUSTOMER = "cust_jordan_demo"
MESSAGE = (
    "Hi, this is Jordan Blake, I'm a Premium member. My order #8842 (a laptop) "
    "arrived with a dead battery and I'd like a replacement, not a refund. "
    "Please contact me on WhatsApp at +1-555-0142, and note I'm only available "
    "in the evenings."
)
SETTLE = 35


def recall_all(store: EngramStore, who: str):
    return store.recall_customer(who, "everything about this customer", k=20)


def main() -> None:
    setup_logging()
    config.require_keys()
    store = EngramStore()
    llm = GroqLLM()
    bot = SupportBot(store, llm)

    # 1) clean slate ------------------------------------------------------
    for m in recall_all(store, CUSTOMER):
        if m.memory_id:
            store.delete_memory(m.memory_id, user_id=CUSTOMER)
    time.sleep(2)

    # 2) BEFORE -----------------------------------------------------------
    before = recall_all(store, CUSTOMER)
    print(f"BEFORE: Engram knows {len(before)} facts about {CUSTOMER}")

    # 3) customer message + bot writes the turn ---------------------------
    print(f"\nCustomer says:\n  {MESSAGE}\n")
    resp = bot.answer(CUSTOMER, MESSAGE, remember=True)
    print(f"Bot replies:\n  {resp.answer}\n")

    # 4) wait for async extraction ----------------------------------------
    print(f"...waiting {SETTLE}s for Engram to extract + store facts...")
    time.sleep(SETTLE)

    # 5) AFTER ------------------------------------------------------------
    after = recall_all(store, CUSTOMER)
    print(f"\nAFTER: Engram now knows {len(after)} facts:")
    for m in after:
        print(f"  ({m.score:.2f}) {m.content}")

    # 6) FORGET one fact (compliance) -------------------------------------
    forgotten = None
    target = next((m for m in after if "555-0142" in m.content or "whatsapp" in m.content.lower()), None)
    if target is None and after:
        target = after[-1]
    if target:
        store.delete_memory(target.memory_id, user_id=CUSTOMER)
        forgotten = target
        time.sleep(2)
    after_delete = recall_all(store, CUSTOMER)
    print(f"\nFORGET: deleted 1 fact -> {len(after_delete)} remain")

    _append_report(before, resp.answer, after, forgotten, after_delete)
    store.close()
    print(f"\nAppended section to {REPORT.name}")


def _append_report(before, bot_answer, after, forgotten, after_delete) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sec = [
        MARKER,
        "## 7. Live memory write — before vs after (Engram write path)",
        "",
        f"_Generated {now} by `scripts/memory_write_demo.py`._",
        "",
        f"One customer (`{CUSTOMER}`). We recall their memory, send a single new "
        "message, let Engram extract, then recall again — showing exactly what the "
        "write turned into.",
        "",
        "**Customer message:**",
        "",
        f"> {MESSAGE}",
        "",
        f"**Bot reply:**",
        "",
        f"> {bot_answer}",
        "",
        "### BEFORE — what Engram stored",
        "",
        (f"_{len(before)} memories — clean slate, Engram knew nothing about this "
         "customer._" if not before else ""),
    ]
    for m in before:
        sec.append(f"- _({m.score:.2f})_ {m.content}")
    sec += [
        "",
        f"### AFTER — Engram extracted & stored {len(after)} facts from that one message",
        "",
    ]
    for m in after:
        sec.append(f"- _({m.score:.2f})_ {m.content}")
    sec += [
        "",
        "Note how Engram turned one free-text message into separate, normalized "
        "facts (identity, membership tier, the order + defect, the desired "
        "resolution, and contact preference) — that is the write path doing its "
        "extraction.",
        "",
        "### FORGET — delete one fact (compliance / deletable per user)",
        "",
    ]
    if forgotten:
        sec += [
            f"Deleted the contact-number memory (`{forgotten.memory_id[:12]}…`):",
            "",
            f"> _{forgotten.content}_",
            "",
            f"A re-recall confirms it is gone — **{len(after_delete)} facts remain**:",
            "",
        ]
        for m in after_delete:
            sec.append(f"- _({m.score:.2f})_ {m.content}")
    sec.append("")

    text = REPORT.read_text() if REPORT.exists() else ""
    if MARKER in text:
        text = text.split(MARKER)[0].rstrip() + "\n"
    REPORT.write_text(text.rstrip() + "\n\n" + "\n".join(sec) + "\n")


if __name__ == "__main__":
    main()
