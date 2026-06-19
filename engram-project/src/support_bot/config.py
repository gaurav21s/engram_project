"""Central configuration loaded from the environment / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = two levels up from this file (src/support_bot/config.py).
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# --- API keys -------------------------------------------------------------
ENGRAM_API_KEY = os.environ.get("ENGRAM_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

# --- Groq LLM -------------------------------------------------------------
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_PRICE_INPUT_PER_M = 0.59   # USD / 1M input tokens
GROQ_PRICE_OUTPUT_PER_M = 0.79  # USD / 1M output tokens

# --- Engram scopes --------------------------------------------------------
KB_SCOPE = "support_kb"   # shared knowledge-base scope for all historical tickets
KB_TOP_K = 4
CUSTOMER_TOP_K = 4
ENGRAM_MAX_LIMIT = 100    # Engram caps retrieval at 100 results

# The default topic configured on the project. Pre-extracted inserts and topic
# filters must target a topic that exists in the project schema; on the free
# tier the only configured topic is "UserKnowledge". (Adding new topics or
# property schemas is a dashboard/project-config action, not an SDK call.)
DEFAULT_TOPIC = "UserKnowledge"

# --- Data -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
TICKETS_FILE = DATA_DIR / "tickets_200.parquet"
NUM_TICKETS = 200
SAMPLE_SEED = 42
HF_PARQUET_URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
HF_DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# --- Artifacts ------------------------------------------------------------
INGESTED_MARKER = ROOT / ".ingested"
OBSERVATIONS_FILE = ROOT / "OBSERVATIONS_PART1.md"


def require_keys() -> None:
    """Fail fast with a clear message if keys are missing."""
    missing = [
        name
        for name, val in (("ENGRAM_API_KEY", ENGRAM_API_KEY), ("GROQ_API_KEY", GROQ_API_KEY))
        if not val
    ]
    if missing:
        raise SystemExit(f"Missing env var(s): {', '.join(missing)}. Add them to .env")
