# Hermes Insider Trading Intelligence Agent

A fully self-contained Python agent pipeline built on [Hermes Agent](https://github.com/NousResearch/hermes-agent) that:

1. **Fetches SEC insider trading data** from the last 24 hours via SEC EDGAR's RSS feed
2. **Identifies the top 5 highest-dollar transactions** and extracts their tickers
3. **Scrapes X (Twitter) tweets** about those tickers via Apify (last 7 days)
4. **Runs sentiment analysis** on up to 100 users via a Hugging Face Gradio API
5. **Implements a closed learning loop** using Hermes's built-in skills system
6. **Serves a RAG chatbot** (Gradio UI) that answers only from the fetched dataset
7. **Generates charts** via `pygwalker` (pagindex-style) when the user asks

---

## Project Structure

```
hermes_insider_agent/
├── config.py                  # All API keys & constants
├── main.py                    # Entry point — runs the full pipeline then starts chatbot
├── agents/
│   ├── sec_agent.py           # Hermes-style tool that fetches SEC data
│   ├── twitter_agent.py       # Hermes-style tool that scrapes X via Apify
│   ├── sentiment_agent.py     # Calls the Gradio sentiment API
│   └── learning_loop.py       # Closed learning loop (Hermes skill persistence)
├── rag/
│   ├── chunker.py             # Chunking strategy definition & execution
│   ├── vector_store.py        # In-memory FAISS vector store
│   └── retriever.py           # Retrieval logic used by the chatbot
├── charts/
│   └── chart_builder.py       # pygwalker chart rendering helper
├── chatbot/
│   └── app.py                 # Gradio chatbot UI (RAG + chart support)
└── data/
    └── (runtime JSON snapshots written here)
```

---

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` → `.env` and fill in your keys:

```
OPENROUTER_API_KEY=sk-or-...
APIFY_API_TOKEN=apify_api_...
```

Run:

```bash
python main.py
```

---

## Sample Chatbot Interactions

**Input:** "What were the biggest insider trades in the last 24 hours?"

**Output:** "Based on the SEC data fetched today, the top 5 transactions by dollar value were: ..."

**Input:** "What is the sentiment on NVDA from Twitter?"

**Output:** "Across 100 analyzed tweets about $NVDA, the overall sentiment is **Positive** (68% positive, 21% neutral, 11% negative). ..."

**Input:** "Show me a chart of sentiment by ticker"

**Output:** *(renders a pygwalker bar chart inline)*