"""
agents/learning_loop.py
───────────────────────
Implements a **closed learning loop** using Hermes Agent's built-in skill
system (https://hermes-agent.nousresearch.com/docs/user-guide/features/skills).

Hermes persists procedural knowledge as Markdown "skill" files in
`~/.hermes/skills/<skill-name>/SKILL.md`.  After each pipeline run we:

  1. Summarise what was learned (top tickers, dominant sentiments, high-value
     trades) using the OpenRouter LLM.
  2. Write/update the SKILL.md file so future Hermes sessions can reference it.
  3. Append a timestamped entry to a run-history log inside the skill directory
     so the agent can detect trends across runs.

This mirrors the "agent-curated memory with periodic nudges" and
"autonomous skill creation after complex tasks" described in the Hermes README.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI
from rich.console import Console

from config import cfg

console = Console()

# ── LLM client (OpenRouter) ───────────────────────────────────────────────────

_llm = OpenAI(
    api_key=cfg.OPENROUTER_API_KEY,
    base_url=cfg.OPENROUTER_BASE_URL,
)


def _summarise_with_llm(prompt: str, max_tokens: int = 512) -> str:
    """Call OpenRouter and return the assistant's text response."""
    if not cfg.OPENROUTER_API_KEY:
        return "(LLM summary unavailable — OPENROUTER_API_KEY not set)"
    try:
        resp = _llm.chat.completions.create(
            model=cfg.OPENROUTER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:  # noqa: BLE001
        return f"(LLM error: {exc})"


# ── Skill directory helpers ────────────────────────────────────────────────────

def _skill_dir() -> Path:
    skill_dir = cfg.HERMES_SKILLS_DIR / cfg.SKILL_NAME
    skill_dir.mkdir(parents=True, exist_ok=True)
    return skill_dir


def _load_existing_skill(skill_file: Path) -> str:
    """Return existing SKILL.md content, or empty string if it doesn't exist."""
    if skill_file.exists():
        return skill_file.read_text(encoding="utf-8")
    return ""


def _load_run_history(history_file: Path) -> list[dict[str, Any]]:
    if history_file.exists():
        try:
            return json.loads(history_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


# ── Public entrypoint ─────────────────────────────────────────────────────────

def run_learning_loop(
    top_transactions: list[dict[str, Any]],
    sentiment_result: dict[str, Any],
) -> None:
    """
    Execute the closed learning loop:

      1. Build a structured summary of this pipeline run.
      2. Ask the LLM to generate an updated insight paragraph.
      3. Upsert the Hermes skill file so future sessions benefit.
      4. Append the run record to the skill's history log.

    Args:
        top_transactions: Output of `fetch_top_sec_transactions()`.
        sentiment_result: Output of `analyse_sentiment_for_users()`.
    """
    console.rule("[bold cyan]Hermes — Closed Learning Loop[/bold cyan]")

    skill_dir    = _skill_dir()
    skill_file   = skill_dir / "SKILL.md"
    history_file = skill_dir / "run_history.json"

    # ── 1. Serialise this run's key facts ─────────────────────────────────
    run_ts    = datetime.now(timezone.utc).isoformat()
    tickers   = [t["ticker"] for t in top_transactions]
    per_ticker_sentiment = sentiment_result.get("per_ticker", {})

    run_summary_data: dict[str, Any] = {
        "run_timestamp":      run_ts,
        "top_tickers":        tickers,
        "top_transactions":   [
            {k: v for k, v in tx.items() if k != "xml_url"}
            for tx in top_transactions
        ],
        "sentiment_per_ticker": per_ticker_sentiment,
        "overall_sentiment":    sentiment_result.get("overall", {}),
    }

    # ── 2. LLM-generated insight ──────────────────────────────────────────
    facts_json = json.dumps(run_summary_data, indent=2, default=str)
    existing   = _load_existing_skill(skill_file)

    prompt = f"""You are an expert financial analyst assistant embedded in the
Hermes Agent learning loop.  Below is structured data from the latest run of
the Insider Trading Intelligence pipeline.

### Current run data (JSON):
{facts_json}

### Existing skill notes (if any):
{existing[-2000:] if existing else "(none yet)"}

Your task:
- Write a concise "SKILL.md" Markdown document (max 400 words) that captures:
  1. What the agent observed this run (top tickers, transaction sizes, sentiments).
  2. Any notable patterns or insights compared to previous runs.
  3. Guidance for future runs (e.g. tickers to watch, sentiment thresholds).
- Format it with clear Markdown headings.
- This file is read by the agent at the start of future sessions to prime its
  understanding.  Be specific and actionable.
"""

    console.log("Generating updated skill insight via LLM…")
    insight = _summarise_with_llm(prompt, max_tokens=600)

    # ── 3. Write / update SKILL.md ────────────────────────────────────────
    skill_file.write_text(insight, encoding="utf-8")
    console.log(f"[green]✓[/green] Skill file updated → {skill_file}")

    # ── 4. Append to run history ──────────────────────────────────────────
    history = _load_run_history(history_file)
    history.append(run_summary_data)
    # Keep last 50 runs to avoid unbounded growth
    history = history[-50:]
    history_file.write_text(json.dumps(history, indent=2, default=str))
    console.log(
        f"[dim]Run #{len(history)} appended to history → {history_file}[/dim]"
    )

    # ── Print a short snippet of the insight to console ───────────────────
    console.log("\n[bold]Learned insight (first 300 chars):[/bold]")
    console.log(insight[:300] + ("…" if len(insight) > 300 else ""))