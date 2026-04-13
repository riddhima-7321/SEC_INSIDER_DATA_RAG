"""
charts/chart_builder.py
────────────────────────
Provides `build_chart_html()` which converts the pipeline's dataset into an
interactive pygwalker (pagindex-style) chart widget embedded as an HTML string.

This is called by the chatbot whenever the user asks for a chart or
visualisation.

pygwalker docs / examples:
  https://docs.kanaries.net/pygwalker
  https://github.com/Kanaries/pygwalker
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pygwalker as pyg
from rich.console import Console

console = Console()


# ── Data builders ─────────────────────────────────────────────────────────────

def _sec_to_df(transactions: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for tx in transactions:
        rows.append({
            "Ticker":       tx.get("ticker", "N/A"),
            "Insider":      tx.get("insider", ""),
            "Transaction":  tx.get("transaction", ""),
            "Shares":       tx.get("shares", 0),
            "Price":        tx.get("price_per_share", 0),
            "Dollar Value": tx.get("dollar_value", 0),
            "Date":         tx.get("date", ""),
        })
    return pd.DataFrame(rows)


def _sentiment_to_df(sentiment_result: dict[str, Any]) -> pd.DataFrame:
    rows = []
    per_ticker = sentiment_result.get("per_ticker", {})
    for ticker, summary in per_ticker.items():
        counts = summary.get("counts", {})
        for label, count in counts.items():
            rows.append({
                "Ticker":    ticker,
                "Sentiment": label,
                "Count":     count,
                "Pct":       round(
                    100 * count / max(summary.get("total", 1), 1), 1
                ),
            })
    return pd.DataFrame(rows)


def _tweets_to_df(
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    rows = []
    for ticker, tweets in tweets_by_ticker.items():
        for tw in tweets:
            rows.append({
                "Ticker":    ticker,
                "Author":    tw.get("author_handle", ""),
                "Likes":     tw.get("likes", 0),
                "Retweets":  tw.get("retweets", 0),
                "Replies":   tw.get("replies", 0),
                "Date":      tw.get("created_at", ""),
            })
    return pd.DataFrame(rows)


# ── Public entrypoint ─────────────────────────────────────────────────────────

def build_chart_html(
    chart_type: str,
    transactions: list[dict[str, Any]],
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
    sentiment_result: dict[str, Any],
) -> str:
    """
    Generate an HTML string containing a pygwalker interactive chart.

    Args:
        chart_type:       One of "sec", "sentiment", "tweets", or "combined".
        transactions:     Top-N SEC transactions.
        tweets_by_ticker: Tweet dataset.
        sentiment_result: Sentiment analysis results.

    Returns:
        HTML string ready to be embedded in the Gradio UI.
    """
    chart_type = chart_type.lower().strip()

    if chart_type == "sentiment":
        df = _sentiment_to_df(sentiment_result)
        spec = {
            "mark": "bar",
            "encoding": {
                "x": {"field": "Ticker",    "type": "nominal"},
                "y": {"field": "Count",     "type": "quantitative"},
                "color": {"field": "Sentiment", "type": "nominal"},
            },
        }
    elif chart_type == "tweets":
        df = _tweets_to_df(tweets_by_ticker)
        spec = None   # Let pygwalker auto-detect

    elif chart_type == "sec":
        df = _sec_to_df(transactions)
        spec = {
            "mark": "bar",
            "encoding": {
                "x": {"field": "Ticker",       "type": "nominal"},
                "y": {"field": "Dollar Value", "type": "quantitative"},
                "color": {"field": "Transaction", "type": "nominal"},
            },
        }
    else:
        # "combined" — merge all three datasets side-by-side
        df_sec  = _sec_to_df(transactions)
        df_sent = _sentiment_to_df(sentiment_result)
        # We render SEC as primary for combined
        df   = df_sec
        spec = None

    if df.empty:
        return "<p>No data available to chart.</p>"

    try:
        html = pyg.to_html(
            df,
            spec=spec,
            use_kernel_calc=True,
            hide_data_source_config=True,
        )
        return html
    except Exception as exc:  # noqa: BLE001
        console.log(f"[red]pygwalker render error: {exc}[/red]")
        # Graceful fallback: plain HTML table
        return df.to_html(index=False, border=1, classes="data-table")