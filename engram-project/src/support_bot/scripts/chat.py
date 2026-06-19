"""Interactive CLI chat. Usage: uv run python -m support_bot.scripts.chat [customer_id]

Commands: :memory  :kb <q>  :usage  :quit
"""
from __future__ import annotations

import sys

from support_bot import config
from support_bot.core import SupportBot
from support_bot.llm import GroqLLM
from support_bot.logging_setup import setup_logging
from support_bot.memory import EngramStore


def main() -> None:
    setup_logging("WARNING")  # keep the chat clean; bump to DEBUG to trace
    config.require_keys()
    customer_id = sys.argv[1] if len(sys.argv) > 1 else "cli_customer"

    store = EngramStore()
    llm = GroqLLM()
    bot = SupportBot(store, llm)
    print(f"Support bot ready (customer={customer_id}). KB ~{store.count_kb_memories()} memories. :quit to exit.\n")

    try:
        while True:
            try:
                msg = input(f"[{customer_id}] you > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not msg:
                continue
            if msg in (":quit", ":q", ":exit"):
                break
            if msg == ":usage":
                u = llm.usage
                print(f"  {u.calls} calls · {u.total_tokens} tok · ${u.cost_usd:.5f}\n")
                continue
            if msg == ":memory":
                hits = store.recall_customer(customer_id, "everything about this customer", k=10)
                for h in hits:
                    print(f"    ({h.score:.2f}) {h.content}")
                print()
                continue
            if msg.startswith(":kb "):
                for h in store.recall_kb(msg[4:].strip()):
                    print(f"    ({h.score:.2f}) {h.content[:110]}")
                print()
                continue

            r = bot.answer(customer_id, msg)
            print(f"\n  bot > {r.answer}")
            print(f"  [{len(r.kb_hits)} KB + {len(r.customer_hits)} cust · "
                  f"{r.usage['total_tokens']} tok · {r.usage['latency_s']}s]\n")
    finally:
        u = llm.usage
        print(f"\nSession: {u.calls} calls · {u.total_tokens} tok · ${u.cost_usd:.5f}")
        store.close()


if __name__ == "__main__":
    main()
