"""
agents/sec_agent.py
───────────────────
Fetches SEC Form 4 (insider trading) filings from the last 24 hours.

Strategy:
  1. Call EFTS search API to get a list of recent Form 4 filings (JSON)
  2. Each hit contains the actual file URL in _source.file_date / entity_name
  3. Use the EDGAR submissions API to get the correct XML URLs per filing
  4. Fall back to demo data if network is blocked
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup
from rich.console import Console

from config import cfg

console = Console()

EDGAR_BASE   = "https://www.sec.gov"
EFTS_BASE    = "https://efts.sec.gov"
REQUEST_DELAY = 0.4

HEADERS = {
    "User-Agent": "ResearchBot contact@research.edu",
    "Accept-Encoding": "gzip, deflate",
}


# ── HTTP helper ────────────────────────────────────────────────────────────────

def _get(url: str, timeout: int = 20, retries: int = 2) -> requests.Response | None:
    for attempt in range(retries):
        try:
            time.sleep(REQUEST_DELAY)
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            console.log(f"[yellow]  ✗ Attempt {attempt+1}/{retries} failed: {exc}[/yellow]")
            if attempt < retries - 1:
                time.sleep(2)
    return None


# ── Parse Form 4 XML ───────────────────────────────────────────────────────────

def _parse_form4_xml(xml_url: str) -> list[dict[str, Any]]:
    resp = _get(xml_url)
    if resp is None:
        return []

    try:
        soup = BeautifulSoup(resp.text, "xml")
    except Exception:
        soup = BeautifulSoup(resp.text, "lxml")

    def _val(tag):
        if tag is None:
            return None
        v = tag.find("value")
        return (v or tag).get_text(strip=True)

    ticker   = _val(soup.find("issuerTradingSymbol")) or "N/A"
    company  = _val(soup.find("issuerName"))          or "Unknown"
    insider  = _val(soup.find("rptOwnerName"))         or "Unknown"
    relation = _val(soup.find("officerTitle") or soup.find("isDirector")) or "Unknown"

    transactions = []
    for tx in soup.find_all("nonDerivativeTransaction"):
        try:
            shares = float(_val(tx.find("transactionShares"))         or 0)
            price  = float(_val(tx.find("transactionPricePerShare"))  or 0)
            date   = _val(tx.find("transactionDate"))                 or "N/A"
            code   = _val(tx.find("transactionAcquiredDisposedCode")) or "N/A"
            if shares == 0 or price == 0:
                continue
            transactions.append({
                "ticker":          ticker,
                "company":         company,
                "insider":         insider,
                "relationship":    relation,
                "date":            date,
                "transaction":     "Buy" if code == "A" else "Sell",
                "shares":          shares,
                "price_per_share": price,
                "dollar_value":    shares * price,
                "xml_url":         xml_url,
            })
        except (ValueError, TypeError, AttributeError):
            continue

    return transactions


# ── Get XML URL from filing index page ────────────────────────────────────────

def _xml_url_from_index(cik: str, accession: str) -> str | None:
    """
    Given CIK and accession number (with dashes), fetch the filing index
    page and return the URL of the Form 4 XML document.
    """
    acc_nodash = accession.replace("-", "")
    index_url  = f"{EDGAR_BASE}/Archives/edgar/data/{cik}/{acc_nodash}/{accession}-index.htm"

    resp = _get(index_url)
    if resp is None:
        return None

    soup = BeautifulSoup(resp.text, "lxml")
    for row in soup.select("table tr"):
        cells = row.find_all("td")
        if len(cells) < 3:
            continue
        doc_type = cells[0].get_text(strip=True)
        link_tag = cells[2].find("a")
        if link_tag and link_tag.get("href", "").endswith(".xml"):
            if doc_type in ("4", "4/A", "") or "form4" in link_tag["href"].lower() or "ownership" in link_tag["href"].lower():
                href = link_tag["href"]
                return (EDGAR_BASE + href) if href.startswith("/") else href

    # Fallback: scan all links for any .xml in the Archives path
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.endswith(".xml") and "/Archives/" in href:
            return (EDGAR_BASE + href) if href.startswith("/") else href

    return None


# ── Main fetch via EDGAR search API ───────────────────────────────────────────

def _fetch_live(start: str, end: str, max_filings: int = 30) -> list[dict[str, Any]]:
    """
    Use the EDGAR full-text search API to find Form 4 filings,
    then fetch and parse each one.
    """
    # Use the proper EDGAR search endpoint (not EFTS)
    search_url = (
        f"{EDGAR_BASE}/cgi-bin/browse-edgar"
        f"?action=getcurrent&type=4&dateb=&owner=include"
        f"&count={max_filings}&search_text=&output=atom"
    )
    console.log(f"[cyan]Fetching EDGAR RSS: {search_url}[/cyan]")

    import feedparser
    feed = feedparser.parse(search_url)

    if not feed.entries:
        console.log("[yellow]RSS returned 0 entries — trying EFTS JSON API[/yellow]")
        return _fetch_via_efts_json(start, end)

    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    console.log(f"RSS returned {len(feed.entries)} entries total")

    transactions: list[dict[str, Any]] = []

    for entry in feed.entries:
        # Check date
        updated = getattr(entry, "updated_parsed", None)
        if updated:
            entry_dt = datetime(*updated[:6], tzinfo=timezone.utc)
            if entry_dt < cutoff:
                continue

        # The entry link is the filing index page
        link = entry.get("link", "")
        if not link:
            continue

        # Extract accession number and CIK from the link
        # Format: https://www.sec.gov/Archives/edgar/data/{CIK}/{ACC}-index.htm
        # or:     https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&...
        try:
            resp = _get(link)
            if resp is None:
                continue
            soup = BeautifulSoup(resp.text, "lxml")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if (".xml" in href) and ("/Archives/" in href):
                    full = (EDGAR_BASE + href) if href.startswith("/") else href
                    txs  = _parse_form4_xml(full)
                    if txs:
                        transactions.extend(txs)
                        break
        except Exception as exc:
            console.log(f"[yellow]  Error processing entry: {exc}[/yellow]")
            continue

    console.log(f"RSS method: parsed {len(transactions)} transactions")
    return transactions


def _fetch_via_efts_json(start: str, end: str) -> list[dict[str, Any]]:
    """
    Use EFTS JSON API. The key fix: the _id field from EFTS is the
    document filename, NOT the accession number. The accession number
    is in _source.period_of_report or derived from the file path.
    We use the _source fields to build the correct index URL.
    """
    url = (
        f"{EFTS_BASE}/LATEST/search-index"
        f"?forms=4&dateRange=custom&startdt={start}&enddt={end}"
        f"&hits.hits._source=period_of_report,display_names,file_date,"
        f"entity_name,file_num,biz_location,inc_states"
    )
    console.log(f"[cyan]EFTS JSON: {url}[/cyan]")

    resp = _get(url, timeout=30)
    if resp is None:
        return []

    try:
        data = resp.json()
    except Exception as e:
        console.log(f"[red]EFTS JSON parse error: {e}[/red]")
        return []

    hits = data.get("hits", {}).get("hits", [])
    console.log(f"EFTS: {len(hits)} hits")

    transactions: list[dict[str, Any]] = []

    for hit in hits[:20]:
        # _id looks like: "0001193125-26-152002:ownership.xml"
        # We need: accession = "0001193125-26-152002", filename = "ownership.xml"
        raw_id = hit.get("_id", "")
        if ":" in raw_id:
            accession, filename = raw_id.rsplit(":", 1)
        else:
            accession = raw_id
            filename  = ""

        if not accession:
            continue

        # CIK: first segment of accession (10 digits, strip leading zeros)
        parts = accession.split("-")
        if len(parts) < 1:
            continue
        cik = str(int(parts[0]))   # "0001193125" -> "1193125"

        acc_nodash = accession.replace("-", "")

        # Build the direct XML URL using the actual filename from _id
        if filename:
            xml_url = f"{EDGAR_BASE}/Archives/edgar/data/{cik}/{acc_nodash}/{filename}"
            txs = _parse_form4_xml(xml_url)
            if txs:
                transactions.extend(txs)
                continue

        # Fallback: try the index page
        xml_url = _xml_url_from_index(cik, accession)
        if xml_url:
            txs = _parse_form4_xml(xml_url)
            transactions.extend(txs)

    console.log(f"EFTS method: parsed {len(transactions)} transactions")
    return transactions


# ── Demo data fallback ────────────────────────────────────────────────────────

def _demo_transactions() -> list[dict[str, Any]]:
    console.log(
        "[bold yellow]⚠  Using demo data — live SEC fetch unavailable.[/bold yellow]\n"
        "[dim]   Happens when SEC EDGAR rate-limits or your network blocks sec.gov.\n"
        "   The full pipeline (Twitter, sentiment, chatbot) still runs normally.[/dim]"
    )
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return [
        {"ticker": "NVDA", "company": "NVIDIA Corporation",   "insider": "Jensen Huang",    "relationship": "CEO",      "date": today, "transaction": "Sell", "shares": 500_000, "price_per_share": 875.40, "dollar_value": 437_700_000, "xml_url": "demo"},
        {"ticker": "TSLA", "company": "Tesla Inc.",            "insider": "Robyn Denholm",   "relationship": "Director", "date": today, "transaction": "Sell", "shares": 300_000, "price_per_share": 182.50, "dollar_value":  54_750_000, "xml_url": "demo"},
        {"ticker": "AAPL", "company": "Apple Inc.",            "insider": "Timothy Cook",    "relationship": "CEO",      "date": today, "transaction": "Sell", "shares": 200_000, "price_per_share": 193.20, "dollar_value":  38_640_000, "xml_url": "demo"},
        {"ticker": "META", "company": "Meta Platforms Inc.",   "insider": "Mark Zuckerberg", "relationship": "CEO",      "date": today, "transaction": "Buy",  "shares":  50_000, "price_per_share": 498.75, "dollar_value":  24_937_500, "xml_url": "demo"},
        {"ticker": "MSFT", "company": "Microsoft Corporation", "insider": "Satya Nadella",   "relationship": "CEO",      "date": today, "transaction": "Sell", "shares":  75_000, "price_per_share": 391.80, "dollar_value":  29_385_000, "xml_url": "demo"},
    ]


# ── Public entrypoint ──────────────────────────────────────────────────────────

def fetch_top_sec_transactions(
    top_n: int = cfg.TOP_N_TRANSACTIONS,
    save_path: Path | None = None,
) -> list[dict[str, Any]]:
    console.rule("[bold cyan]SEC EDGAR — Form 4 Insider Trades (last 24h)[/bold cyan]")

    now    = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=24)
    start  = cutoff.strftime("%Y-%m-%d")
    end    = now.strftime("%Y-%m-%d")
    console.log(f"Date range: [bold]{start}[/bold] → [bold]{end}[/bold]")

    # Step 1: try RSS (most reliable for recent filings)
    all_tx = _fetch_live(start, end)

    # Step 2: if RSS gave nothing, try EFTS JSON directly
    if not all_tx:
        console.log("[yellow]RSS method failed — trying EFTS JSON...[/yellow]")
        all_tx = _fetch_via_efts_json(start, end)

    # Step 3: demo data fallback
    if not all_tx:
        all_tx = _demo_transactions()

    valid = [t for t in all_tx if t.get("dollar_value", 0) > 0]
    valid.sort(key=lambda x: x["dollar_value"], reverse=True)
    top = valid[:top_n]

    console.log(f"\n[green]Top {len(top)} transactions by dollar value:[/green]")
    for i, tx in enumerate(top, 1):
        console.log(
            f"  {i}. [bold]{tx['ticker']}[/bold] — {tx['insider']} — "
            f"${tx['dollar_value']:,.0f} ({tx['transaction']})"
        )

    if save_path is None:
        save_path = cfg.DATA_DIR / "sec_transactions.json"
    save_path.write_text(json.dumps(all_tx, indent=2, default=str))
    console.log(f"[dim]Saved {len(all_tx)} transactions → {save_path}[/dim]")

    return top


def get_top_tickers(transactions: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for tx in transactions:
        t = tx.get("ticker", "N/A")
        if t and t != "N/A" and t not in seen:
            seen.add(t)
            result.append(t)
    return result