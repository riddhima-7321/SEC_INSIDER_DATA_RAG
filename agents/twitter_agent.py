"""
agents/twitter_agent.py
───────────────────────
Hermes-style agent tool that uses the Apify platform to scrape recent tweets
from X (formerly Twitter) about a list of stock tickers.

The public entrypoint is `fetch_tweets_for_tickers()`, which returns a dict
mapping each ticker to a list of tweet dicts.

Actor used: apidojo/tweet-scraper  (available on Apify's free tier)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from apify_client import ApifyClient
from rich.console import Console

from config import cfg

console = Console()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_query(ticker: str, lookback_days: int) -> str:
    """Build a Twitter search query string for a given ticker."""
    since_date = (
        datetime.now(timezone.utc) - timedelta(days=lookback_days)
    ).strftime("%Y-%m-%d")
    # cashtag + keyword search; exclude retweets for quality signal
    return f"${ticker} lang:en since:{since_date} -filter:retweets"


def _normalise_tweet(raw: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Flatten an Apify tweet record into a clean, consistent dict."""
    author = raw.get("author", {}) or {}
    return {
        "ticker":        ticker,
        "tweet_id":      raw.get("id", ""),
        "text":          raw.get("text", ""),
        "author_id":     author.get("id", ""),
        "author_handle": author.get("userName", ""),
        "author_name":   author.get("displayName", ""),
        "created_at":    raw.get("createdAt", ""),
        "likes":         raw.get("likeCount", 0),
        "retweets":      raw.get("retweetCount", 0),
        "replies":       raw.get("replyCount", 0),
        "url":           raw.get("url", ""),
    }


# ── Public entrypoint ─────────────────────────────────────────────────────────

def fetch_tweets_for_tickers(
    tickers: list[str],
    max_per_ticker: int = cfg.MAX_TWEETS_PER_TICKER,
    lookback_days: int = cfg.TWITTER_LOOKBACK_DAYS,
    save_path: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Scrape recent tweets about each ticker from X via Apify.

    Args:
        tickers:        List of stock ticker symbols (e.g. ["NVDA", "TSLA"]).
        max_per_ticker: Maximum tweets to fetch per ticker.
        lookback_days:  How many days back to search (default: 7).
        save_path:      Optional path to write the raw JSON output.

    Returns:
        Dict mapping ticker → list of normalised tweet dicts.
    """
    console.rule("[bold cyan]Apify — X/Twitter Tweet Scraper[/bold cyan]")

    if not cfg.APIFY_API_TOKEN:
        console.log("[red]APIFY_API_TOKEN not set — skipping tweet fetch[/red]")
        return {t: [] for t in tickers}

    client = ApifyClient(cfg.APIFY_API_TOKEN)
    results: dict[str, list[dict[str, Any]]] = {}

    for ticker in tickers:
        query = _build_query(ticker, lookback_days)
        console.log(f"Fetching tweets for [bold]${ticker}[/bold] — query: {query!r}")

        run_input = {
            "searchTerms":    [query],
            "maxItems":       max_per_ticker,
            "queryType":      "Latest",
            "tweetLanguage":  "en",
        }

        try:
            run = client.actor(cfg.APIFY_TWITTER_ACTOR).call(run_input=run_input)
            raw_items = list(
                client.dataset(run["defaultDatasetId"]).iterate_items()
            )
            tweets = [_normalise_tweet(item, ticker) for item in raw_items]
            results[ticker] = tweets
            console.log(
                f"  [green]✓[/green] {len(tweets)} tweets fetched for ${ticker}"
            )
        except Exception as exc:  # noqa: BLE001
            console.log(f"  [red]✗[/red] Failed for ${ticker}: {exc}")
            results[ticker] = []

    # Persist
    if save_path is None:
        save_path = cfg.DATA_DIR / "tweets.json"

    save_path.write_text(json.dumps(results, indent=2, default=str))
    total = sum(len(v) for v in results.values())
    console.log(f"[dim]Saved {total} tweets → {save_path}[/dim]")

    return results


def collect_unique_users(
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
    max_users: int = cfg.MAX_USERS_TO_ANALYSE,
) -> list[dict[str, Any]]:
    """
    Collect up to `max_users` unique X users from the tweet dataset.
    Returns a list of dicts with user meta + a sample of their tweet text.
    """
    seen_ids: set[str] = set()
    users: list[dict[str, Any]] = []

    for ticker, tweets in tweets_by_ticker.items():
        for tw in tweets:
            uid = tw.get("author_id", "")
            if uid and uid not in seen_ids:
                seen_ids.add(uid)
                users.append({
                    "author_id":     uid,
                    "author_handle": tw.get("author_handle", ""),
                    "author_name":   tw.get("author_name", ""),
                    "ticker":        ticker,
                    "sample_text":   tw.get("text", ""),
                })
            if len(users) >= max_users:
                return users

    return users