"""End-to-end evaluation. Writes OBSERVATIONS_PART1.md (Engram token-efficiency focus).

Suites:
  1. Token efficiency  - Engram vs raw-chunk VDB context tokens per query.
  2. Grounding quality  - what Engram recalls for support queries.
  3. Per-customer memory - multi-turn recall of a customer's facts.
"""
from __future__ import annotations

import time

from support_bot import config
from support_bot.analysis import EvalResults, build_observations_md, compare_token_usage
from support_bot.core import SupportBot
from support_bot.data import load_tickets
from support_bot.llm import GroqLLM
from support_bot.logging_setup import get_logger, setup_logging
from support_bot.memory import EngramStore

log = get_logger(__name__)

KB_QUERIES = [
    "I want to cancel my order, how do I do that?",
    "How can I get a refund for an item I never received?",
    "I need a copy of the invoice for my last purchase.",
    "I'm trying to reach a human agent but can't find how.",
    "Where is my delivery? It's late.",
    "How do I unsubscribe from your newsletter?",
]

MEMORY_CUSTOMER = "cust_sarah_demo"
SEED_TURNS = [
    "Hi, I'm Sarah Chen. My order number is 4471 and it arrived with a cracked "
    "screen. I'd like a refund.",
    "Also, please always contact me by email at sarah.chen@example.com, never by "
    "phone - I work night shifts.",
]
RECALL_TURN = "Hi again - any update on my issue? And remind me how you'll reach me."


def main() -> None:
    setup_logging()
    config.require_keys()

    tickets = load_tickets()
    store = EngramStore()
    llm = GroqLLM()
    bot = SupportBot(store, llm)

    kb_size = store.count_kb_memories()
    log.info("KB holds ~%d memories; starting evaluation", kb_size)

    # --- Suite 1: token efficiency (Engram vs raw VDB) -------------------
    token_cmp = compare_token_usage(store, tickets, KB_QUERIES)
    log.info("token efficiency: -%.0f%% context tokens vs raw VDB",
             token_cmp.overall_reduction_pct)

    # --- Suite 2: grounding quality (one-shot answers) -------------------
    grounding = []
    for q in KB_QUERIES:
        r = bot.answer(f"eval_{abs(hash(q)) % 1000}", q, remember=False)
        grounding.append({"query": q, "kb_hits": r.kb_hits, "answer": r.answer, "usage": r.usage})

    # --- Suite 3: per-customer memory ------------------------------------
    for turn in SEED_TURNS:
        bot.answer(MEMORY_CUSTOMER, turn, remember=True)
    settle = 35
    log.info("waiting %ds for Engram to extract customer memories", settle)
    time.sleep(settle)

    r = bot.answer(MEMORY_CUSTOMER, RECALL_TURN, remember=True)
    remembered = " ".join(h.content for h in r.customer_hits).lower()
    checks = {
        "order #4471": "4471" in remembered,
        "refund / damage": any(w in remembered for w in ("refund", "crack", "damag")),
        "email contact preference": "email" in remembered or "sarah" in remembered,
    }
    log.info("memory recall checks: %s", {k: ("pass" if v else "miss") for k, v in checks.items()})
    memory_recall = {
        "customer": MEMORY_CUSTOMER, "query": RECALL_TURN,
        "customer_hits": r.customer_hits, "answer": r.answer, "checks": checks,
    }

    # --- Report ----------------------------------------------------------
    results = EvalResults(kb_size, grounding, memory_recall, token_cmp, llm.usage)
    config.OBSERVATIONS_FILE.write_text(build_observations_md(results))
    store.close()
    log.info("wrote %s", config.OBSERVATIONS_FILE.name)


if __name__ == "__main__":
    main()
