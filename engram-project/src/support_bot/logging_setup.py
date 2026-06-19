"""Project logging. Short, debug-friendly one-liners.

Format: `HH:MM:SS L name | message`  (L = single-letter level).
Call `setup_logging()` once at an entrypoint; use `get_logger(__name__)`
everywhere else.
"""
from __future__ import annotations

import logging
import os

_CONFIGURED = False


class _ShortFormatter(logging.Formatter):
    """Single-letter level + bare module name for compact lines."""

    def format(self, record: logging.LogRecord) -> str:
        record.lvl = record.levelname[0]
        record.short = record.name.replace("support_bot.", "")
        return super().format(record)


def setup_logging(level: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    lvl = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler()
    handler.setFormatter(_ShortFormatter("%(asctime)s %(lvl)s %(short)s | %(message)s", "%H:%M:%S"))
    root = logging.getLogger("support_bot")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(lvl)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
