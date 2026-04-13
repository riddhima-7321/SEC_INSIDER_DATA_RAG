"""
config.py — Central configuration loaded from .env
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env")


@dataclass(frozen=True)
class Config:
    # ── OpenRouter ──────────────────────────────────────────────────────────
    OPENROUTER_API_KEY: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", "")
    )
    # Free models confirmed working on OpenRouter (no billing required):
    #   "mistralai/mistral-7b-instruct:free"
    #   "meta-llama/llama-3.1-8b-instruct:free"
    #   "google/gemma-3-12b-it:free"
    #   "qwen/qwen3-8b:free"
    OPENROUTER_MODEL: str = field(
        default_factory=lambda: os.environ.get(
            "OPENROUTER_MODEL", "mistralai/mistral-7b-instruct:free"
        )
    )
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # ── Apify ───────────────────────────────────────────────────────────────
    APIFY_API_TOKEN: str = field(
        default_factory=lambda: os.environ.get("APIFY_API_TOKEN", "")
    )
    APIFY_TWITTER_ACTOR: str = "apidojo/tweet-scraper"

    # ── Pipeline limits ─────────────────────────────────────────────────────
    TOP_N_TRANSACTIONS: int = 5
    MAX_TWEETS_PER_TICKER: int = int(os.environ.get("MAX_TWEETS_PER_TICKER", "20"))
    MAX_USERS_TO_ANALYSE: int = int(os.environ.get("MAX_USERS_TO_ANALYSE", "100"))
    TWITTER_LOOKBACK_DAYS: int = 7

    # ── RAG / Chunking ──────────────────────────────────────────────────────
    CHUNK_MAX_SENTENCES: int = 3
    CHUNK_OVERLAP_SENTENCES: int = 1
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    RAG_TOP_K: int = 5

    # ── Sentiment API ───────────────────────────────────────────────────────
    SENTIMENT_SPACE: str = "riddhima/Sentiment-analyzer"

    # ── Hermes learning-loop ────────────────────────────────────────────────
    HERMES_SKILLS_DIR: Path = field(
        default_factory=lambda: Path.home() / ".hermes" / "skills"
    )
    SKILL_NAME: str = "insider-trading-intel"

    # ── Data persistence ────────────────────────────────────────────────────
    DATA_DIR: Path = field(
        default_factory=lambda: Path(os.environ.get("DATA_DIR", "data"))
    )


cfg = Config()
cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)