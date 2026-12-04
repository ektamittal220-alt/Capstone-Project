"""Central settings for Part D (and the Part E API). No secrets live here: every model is open-source and local.

Backends are chosen with environment variables (default "auto" = try the real model, fall back if it cannot load):
    PARTD_LLM    = auto | qwen  | stub     language model for triage / answers / judge / security classifier
    PARTD_EMBED  = auto | minilm | tfidf   embedding model (tfidf = the brief's fallback if the download is blocked)
    PARTD_RERANK = auto | cross | none     cross-encoder re-ranker (none = row (d) equals row (c))
Set a value to the real name (qwen / minilm / cross) to FAIL LOUDLY instead of silently falling back.
"""
import os

SEED = 42
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
HELP_CENTER, GOLDEN, OOS, TICKETS = "data/help_center.json", "data/golden_set.json", "data/oos_questions.json", "data/tickets.csv"
BEST_RETRIEVER_FILE, GUARD_THRESHOLD_FILE = "data/best_retriever.json", "data/guard_threshold.json"
REPORT = "reports/partD_support_assistant.md"

REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
RRF_K, TOP_K = 60, 10
DEFAULT_STRATEGY, DEFAULT_THRESHOLD = "hybrid", 0.35


def choice(env_name, allowed):
    v = os.environ.get(env_name, "auto").strip().lower()
    if v not in allowed:
        raise ValueError(f"{env_name}={v!r}; allowed values: {allowed}")
    return v
