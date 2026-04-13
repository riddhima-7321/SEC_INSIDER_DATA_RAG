"""
agents/sentiment_agent.py
─────────────────────────
Hermes-style agent tool that calls the public Hugging Face Gradio Space
`riddhima/Sentiment-analyzer` to label each piece of text as Positive,
Negative, or Neutral.

Public entrypoint: `analyse_sentiment_for_users()`
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from gradio_client import Client
from rich.console import Console
from rich.progress import track

from config import cfg

console = Console()

# ── Constants ────────────────────────────────────────────────────────────────

_LABEL_MAP: dict[str, str] = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral":  "Neutral",
    "pos":      "Positive",
    "neg":      "Negative",
    "neu":      "Neutral",
}

_REQUEST_DELAY = 0.4   # seconds between API calls (rate-limit courtesy)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _normalise_label(raw: str) -> str:
    """Map raw API output to a canonical Positive / Negative / Neutral label."""
    key = raw.strip().lower().split()[0] if raw else "neutral"
    return _LABEL_MAP.get(key, "Neutral")


def _call_sentiment_api(client: Client, text: str) -> str:
    """Call the Gradio predict endpoint and return a normalised label."""
    try:
        raw_result = client.predict(text=text, api_name="/predict")
        return _normalise_label(str(raw_result))
    except Exception as exc:  # noqa: BLE001
        console.log(f"[yellow]Sentiment API error: {exc}[/yellow]")
        return "Neutral"


# ── Public entrypoint ─────────────────────────────────────────────────────────

def analyse_sentiment_for_users(
    users: list[dict[str, Any]],
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
    save_path: Path | None = None,
) -> dict[str, Any]:
    """
    Run sentiment analysis for up to `cfg.MAX_USERS_TO_ANALYSE` unique X users.

    Strategy:
      - For each user, gather all their tweets from the dataset.
      - Concatenate tweet texts (truncated to 512 chars total) and call the API.
      - Aggregate per-ticker and overall sentiment counts.

    Args:
        users:            List from `collect_unique_users()`.
        tweets_by_ticker: Full tweet dataset (ticker → [tweet dicts]).
        save_path:        Optional JSON output path.

    Returns:
        Nested dict with per-user labels, per-ticker aggregates, and totals.
    """
    console.rule("[bold cyan]Sentiment Analysis — up to 100 X users[/bold cyan]")

    # Build a lookup: author_id → all their tweets (across tickers)
    user_tweet_map: dict[str, list[str]] = defaultdict(list)
    for _, tweets in tweets_by_ticker.items():
        for tw in tweets:
            uid = tw.get("author_id", "")
            text = tw.get("text", "").strip()
            if uid and text:
                user_tweet_map[uid].append(text)

    gradio_client = Client(cfg.SENTIMENT_SPACE)

    per_user_results: list[dict[str, Any]] = []
    ticker_aggregate: dict[str, dict[str, int]] = defaultdict(
        lambda: {"Positive": 0, "Negative": 0, "Neutral": 0}
    )
    overall: dict[str, int] = {"Positive": 0, "Negative": 0, "Neutral": 0}

    analyse_set = users[: cfg.MAX_USERS_TO_ANALYSE]

    for user in track(analyse_set, description="Analysing users…"):
        uid    = user["author_id"]
        ticker = user["ticker"]

        # Aggregate this user's tweets into a single input string
        raw_texts   = user_tweet_map.get(uid, [user.get("sample_text", "")])
        combined    = " | ".join(raw_texts)[:512]   # cap at 512 chars

        label = _call_sentiment_api(gradio_client, combined)
        time.sleep(_REQUEST_DELAY)

        record = {
            "author_id":     uid,
            "author_handle": user.get("author_handle", ""),
            "ticker":        ticker,
            "sentiment":     label,
            "text_sample":   combined[:200],
        }
        per_user_results.append(record)
        ticker_aggregate[ticker][label] += 1
        overall[label] += 1

    # Compute dominant sentiment per ticker
    ticker_summary: dict[str, dict[str, Any]] = {}
    for ticker, counts in ticker_aggregate.items():
        dominant = max(counts, key=lambda k: counts[k])
        total    = sum(counts.values())
        ticker_summary[ticker] = {
            "counts":   counts,
            "dominant": dominant,
            "total":    total,
            "pct_positive": round(100 * counts["Positive"] / max(total, 1), 1),
            "pct_negative": round(100 * counts["Negative"] / max(total, 1), 1),
            "pct_neutral":  round(100 * counts["Neutral"]  / max(total, 1), 1),
        }

    result: dict[str, Any] = {
        "per_user":      per_user_results,
        "per_ticker":    ticker_summary,
        "overall":       overall,
        "users_analysed": len(per_user_results),
    }

    # Pretty-print summary
    console.log("\n[green]Sentiment summary by ticker:[/green]")
    for ticker, summary in ticker_summary.items():
        console.log(
            f"  [bold]${ticker}[/bold]: "
            f"{summary['dominant']} — "
            f"Pos {summary['pct_positive']}% / "
            f"Neg {summary['pct_negative']}% / "
            f"Neu {summary['pct_neutral']}%"
        )

    # Persist
    if save_path is None:
        save_path = cfg.DATA_DIR / "sentiment.json"

    save_path.write_text(json.dumps(result, indent=2, default=str))
    console.log(f"[dim]Saved sentiment data → {save_path}[/dim]")

    return result