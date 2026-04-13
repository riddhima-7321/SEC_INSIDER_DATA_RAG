"""
rag/chunker.py
──────────────
Defines and executes the **chunking strategy** used to build the RAG index
from the SEC and X data collected by the pipeline.

Chunking Strategy — "Sentence-window with overlap"
───────────────────────────────────────────────────
Rationale: the dataset mixes short tweet texts (1–3 sentences) with longer
SEC filing summaries (multi-sentence paragraphs).  A fixed-token approach
would split tweets at random boundaries, losing context.  Instead we:

  1. Split each document into sentences using a simple regex (handles common
     abbreviations and ellipses without requiring heavy NLP libraries).
  2. Group sentences into windows of `CHUNK_MAX_SENTENCES` with an overlap
     of `CHUNK_OVERLAP_SENTENCES` so queries landing near a chunk boundary
     still retrieve relevant context from the neighbouring chunk.
  3. Attach rich metadata to every chunk (ticker, source type, date, author)
     so the chatbot can cite its sources.

Chunk schema:
  {
    "id":       str,          # unique chunk identifier
    "text":     str,          # chunk text (passed to the embedding model)
    "metadata": {
        "source":   "sec" | "tweet" | "sentiment",
        "ticker":   str,
        "date":     str,
        "author":   str | None,
        "sentiment": str | None,
    }
  }
"""

from __future__ import annotations

import re
from typing import Any

from config import cfg


# ── Sentence splitter ─────────────────────────────────────────────────────────

_SENTENCE_END = re.compile(
    r"""
    (?<!\w\.\w.)          # not mid-acronym (U.S.A.)
    (?<![A-Z][a-z]\.)     # not after honorifics (Mr., Dr.)
    (?<!\d\.)             # not after decimal numbers
    (?<=[.!?])            # must end with terminal punctuation
    \s+                   # followed by whitespace
    """,
    re.VERBOSE,
)


def _split_sentences(text: str) -> list[str]:
    """Split `text` into a list of sentences."""
    raw = _SENTENCE_END.split(text.strip())
    return [s.strip() for s in raw if s.strip()]


def _window_sentences(
    sentences: list[str],
    window: int = cfg.CHUNK_MAX_SENTENCES,
    overlap: int = cfg.CHUNK_OVERLAP_SENTENCES,
) -> list[str]:
    """
    Group sentences into overlapping windows.
    Returns a list of chunk strings.
    """
    if not sentences:
        return []
    chunks: list[str] = []
    step = max(1, window - overlap)
    i = 0
    while i < len(sentences):
        chunk_sentences = sentences[i : i + window]
        chunks.append(" ".join(chunk_sentences))
        i += step
    return chunks


# ── Document builders ─────────────────────────────────────────────────────────

def _chunks_from_sec(transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for tx in transactions:
        # Build a prose description of the transaction
        prose = (
            f"{tx['insider']} ({tx['relationship']}) of {tx['company']} "
            f"({tx['ticker']}) performed a {tx['transaction']} of "
            f"{tx['shares']:,.0f} shares at ${tx['price_per_share']:.2f} per share "
            f"on {tx['date']}, totalling ${tx['dollar_value']:,.0f}."
        )
        sentences = _split_sentences(prose)
        for j, window_text in enumerate(_window_sentences(sentences)):
            chunks.append({
                "id":   f"sec_{tx['ticker']}_{j}",
                "text": window_text,
                "metadata": {
                    "source":    "sec",
                    "ticker":    tx["ticker"],
                    "date":      tx.get("date", ""),
                    "author":    tx.get("insider"),
                    "sentiment": None,
                },
            })
    return chunks


def _chunks_from_tweets(
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for ticker, tweets in tweets_by_ticker.items():
        for tw in tweets:
            text = tw.get("text", "").strip()
            if not text:
                continue
            sentences = _split_sentences(text)
            for j, window_text in enumerate(_window_sentences(sentences)):
                chunks.append({
                    "id":   f"tweet_{tw.get('tweet_id', ticker + str(j))}_{j}",
                    "text": window_text,
                    "metadata": {
                        "source":    "tweet",
                        "ticker":    ticker,
                        "date":      tw.get("created_at", ""),
                        "author":    tw.get("author_handle"),
                        "sentiment": None,
                    },
                })
    return chunks


def _chunks_from_sentiment(
    sentiment_result: dict[str, Any],
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    per_ticker = sentiment_result.get("per_ticker", {})
    for ticker, summary in per_ticker.items():
        prose = (
            f"Sentiment analysis for ${ticker}: "
            f"dominant sentiment is {summary['dominant']}. "
            f"{summary['pct_positive']}% of analysed users are Positive, "
            f"{summary['pct_negative']}% Negative, "
            f"{summary['pct_neutral']}% Neutral "
            f"(based on {summary['total']} users)."
        )
        sentences = _split_sentences(prose)
        for j, window_text in enumerate(_window_sentences(sentences)):
            chunks.append({
                "id":   f"sentiment_{ticker}_{j}",
                "text": window_text,
                "metadata": {
                    "source":    "sentiment",
                    "ticker":    ticker,
                    "date":      "",
                    "author":    None,
                    "sentiment": summary["dominant"],
                },
            })
    return chunks


# ── Public entrypoint ─────────────────────────────────────────────────────────

def build_chunks(
    top_transactions: list[dict[str, Any]],
    tweets_by_ticker: dict[str, list[dict[str, Any]]],
    sentiment_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Build the complete set of RAG chunks from all data sources.

    Returns:
        List of chunk dicts ready for embedding and indexing.
    """
    chunks: list[dict[str, Any]] = []
    chunks.extend(_chunks_from_sec(top_transactions))
    chunks.extend(_chunks_from_tweets(tweets_by_ticker))
    chunks.extend(_chunks_from_sentiment(sentiment_result))
    return chunks