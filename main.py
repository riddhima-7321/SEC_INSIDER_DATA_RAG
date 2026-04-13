"""
main.py
───────
Master entry point for the Hermes Insider Trading Intelligence Agent.

Pipeline execution order:
  1.  [SEC Agent]        Fetch Form 4 insider trades from the last 24 hours
  2.  [SEC Agent]        Identify top-5 by dollar value & extract tickers
  3.  [Twitter Agent]    Scrape X/Twitter for those tickers (last 7 days)
  4.  [Sentiment Agent]  Run sentiment analysis on up to 100 unique users
  5.  [Learning Loop]    Persist insights as a Hermes skill (closed loop)
  6.  [RAG / Chunker]    Chunk all collected data with sentence-window strategy
  7.  [Vector Store]     Embed chunks into FAISS index
  8.  [Chatbot]          Launch Gradio chatbot backed by the RAG index

Run:
    python main.py
    python main.py --no-chat          # pipeline only, skip chatbot
    python main.py --share            # expose public Gradio share link
    python main.py --load-cached      # skip live fetches, reuse data/ snapshots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

# ── Local imports ─────────────────────────────────────────────────────────────
from config import cfg

from agents.sec_agent       import fetch_top_sec_transactions, get_top_tickers
from agents.twitter_agent   import fetch_tweets_for_tickers, collect_unique_users
from agents.sentiment_agent import analyse_sentiment_for_users
from agents.learning_loop   import run_learning_loop

from rag.chunker        import build_chunks
from rag.vector_store   import VectorStore
from rag.retriever      import Retriever

from chatbot.app import launch_chatbot

console = Console()


# ── CLI arguments ─────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hermes Insider Trading Intelligence Agent"
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="Run the data pipeline only; do not start the chatbot.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link for the chatbot.",
    )
    parser.add_argument(
        "--load-cached",
        action="store_true",
        help=(
            "Skip live SEC & Twitter fetches and load existing JSON snapshots "
            "from the data/ directory.  Useful for development / offline testing."
        ),
    )
    return parser.parse_args()


# ── Cached data loaders ───────────────────────────────────────────────────────

def _load_cached_sec() -> list[dict]:
    path = cfg.DATA_DIR / "sec_transactions.json"
    if not path.exists():
        console.log(f"[red]Cached SEC file not found: {path}[/red]")
        sys.exit(1)
    all_tx = json.loads(path.read_text())
    valid  = [t for t in all_tx if t.get("dollar_value", 0) > 0]
    valid.sort(key=lambda x: x["dollar_value"], reverse=True)
    console.log(f"Loaded {len(all_tx)} cached SEC transactions from {path}")
    return valid[: cfg.TOP_N_TRANSACTIONS]


def _load_cached_tweets() -> dict[str, list[dict]]:
    path = cfg.DATA_DIR / "tweets.json"
    if not path.exists():
        console.log(f"[red]Cached tweets file not found: {path}[/red]")
        sys.exit(1)
    data = json.loads(path.read_text())
    console.log(f"Loaded cached tweets from {path}")
    return data


def _load_cached_sentiment() -> dict:
    path = cfg.DATA_DIR / "sentiment.json"
    if not path.exists():
        console.log(f"[red]Cached sentiment file not found: {path}[/red]")
        sys.exit(1)
    data = json.loads(path.read_text())
    console.log(f"Loaded cached sentiment from {path}")
    return data


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(load_cached: bool = False) -> tuple[list, dict, dict]:
    """
    Execute the full data-collection and analysis pipeline.

    Returns:
        (top_transactions, tweets_by_ticker, sentiment_result)
    """

    # ── Step 1 & 2: SEC insider trades ────────────────────────────────────────
    if load_cached:
        top_transactions = _load_cached_sec()
    else:
        top_transactions = fetch_top_sec_transactions(
            top_n=cfg.TOP_N_TRANSACTIONS,
        )

    tickers = get_top_tickers(top_transactions)
    console.log(f"\nTop tickers identified: [bold]{', '.join(tickers)}[/bold]\n")

    if not tickers:
        console.log(
            "[red]No valid tickers extracted from SEC data — "
            "check your network / SEC feed.[/red]"
        )
        sys.exit(1)

    # ── Step 3: X/Twitter scraping ────────────────────────────────────────────
    if load_cached:
        tweets_by_ticker = _load_cached_tweets()
    else:
        tweets_by_ticker = fetch_tweets_for_tickers(
            tickers=tickers,
            max_per_ticker=cfg.MAX_TWEETS_PER_TICKER,
            lookback_days=cfg.TWITTER_LOOKBACK_DAYS,
        )

    # ── Step 4: Sentiment analysis ────────────────────────────────────────────
    if load_cached:
        sentiment_result = _load_cached_sentiment()
    else:
        unique_users     = collect_unique_users(
            tweets_by_ticker, max_users=cfg.MAX_USERS_TO_ANALYSE
        )
        sentiment_result = analyse_sentiment_for_users(
            users=unique_users,
            tweets_by_ticker=tweets_by_ticker,
        )

    # ── Step 5: Hermes closed learning loop ───────────────────────────────────
    run_learning_loop(
        top_transactions=top_transactions,
        sentiment_result=sentiment_result,
    )

    return top_transactions, tweets_by_ticker, sentiment_result


def build_rag_index(
    top_transactions: list,
    tweets_by_ticker: dict,
    sentiment_result: dict,
) -> Retriever:
    """
    Build the RAG index from all collected data.

    Returns:
        A configured `Retriever` ready to answer questions.
    """
    console.rule("[bold cyan]RAG — Building Vector Index[/bold cyan]")

    chunks = build_chunks(
        top_transactions=top_transactions,
        tweets_by_ticker=tweets_by_ticker,
        sentiment_result=sentiment_result,
    )
    console.log(f"Total chunks generated: [bold]{len(chunks)}[/bold]")

    # Log chunk-type breakdown
    from collections import Counter
    source_counts = Counter(c["metadata"]["source"] for c in chunks)
    for src, cnt in source_counts.items():
        console.log(f"  {src:<12} {cnt} chunks")

    vs = VectorStore()
    vs.build(chunks)

    return Retriever(vs)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    console.print(
        Panel.fit(
            "[bold cyan]Hermes Insider Trading Intelligence Agent[/bold cyan]\n"
            "SEC EDGAR  ·  X/Twitter  ·  Sentiment  ·  RAG Chatbot",
            border_style="cyan",
        )
    )

    # ── Validate required config ───────────────────────────────────────────────
    warnings: list[str] = []
    if not cfg.OPENROUTER_API_KEY:
        warnings.append("OPENROUTER_API_KEY not set — LLM answers will be degraded")
    if not cfg.APIFY_API_TOKEN and not args.load_cached:
        warnings.append("APIFY_API_TOKEN not set — Twitter fetch will be skipped")

    for w in warnings:
        console.log(f"[yellow]⚠ {w}[/yellow]")

    # ── Run pipeline ───────────────────────────────────────────────────────────
    top_transactions, tweets_by_ticker, sentiment_result = run_pipeline(
        load_cached=args.load_cached
    )

    # ── Build RAG index ────────────────────────────────────────────────────────
    retriever = build_rag_index(top_transactions, tweets_by_ticker, sentiment_result)

    # ── Pipeline summary ───────────────────────────────────────────────────────
    console.print(
        Panel(
            f"[green]Pipeline complete![/green]\n\n"
            f"  SEC transactions analysed : {len(top_transactions)}\n"
            f"  Tickers                   : {', '.join(get_top_tickers(top_transactions))}\n"
            f"  Tweets fetched            : {sum(len(v) for v in tweets_by_ticker.values())}\n"
            f"  Users sentiment-analysed  : {sentiment_result.get('users_analysed', 0)}\n"
            f"  Hermes skill updated      : ✓\n"
            f"  RAG index built           : ✓",
            title="Summary",
            border_style="green",
        )
    )

    # ── Launch chatbot (optional) ──────────────────────────────────────────────
    if not args.no_chat:
        launch_chatbot(
            retriever=retriever,
            transactions=top_transactions,
            tweets_by_ticker=tweets_by_ticker,
            sentiment_result=sentiment_result,
            share=args.share,
        )
    else:
        console.log("[dim]--no-chat flag set; skipping chatbot launch.[/dim]")


if __name__ == "__main__":
    main()