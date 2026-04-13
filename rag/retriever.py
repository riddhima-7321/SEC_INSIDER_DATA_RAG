"""
rag/retriever.py
────────────────
Ties together the FAISS vector store and the OpenRouter LLM to produce
grounded, source-cited answers that are strictly limited to the fetched
SEC + X dataset.

The `Retriever` class is used by the Gradio chatbot in `chatbot/app.py`.
"""

from __future__ import annotations

from typing import Any

from openai import OpenAI
from rich.console import Console

from config import cfg
from rag.vector_store import VectorStore

console = Console()

# ── LLM client ────────────────────────────────────────────────────────────────

_llm = OpenAI(
    api_key=cfg.OPENROUTER_API_KEY,
    base_url=cfg.OPENROUTER_BASE_URL,
)

_SYSTEM_PROMPT = """You are a financial intelligence assistant.
You ONLY answer questions based on the context passages provided below.
If the answer cannot be found in the provided context, say:
"I don't have enough information in the fetched dataset to answer that."

When citing sources, mention whether data comes from SEC filings or X (Twitter).
Be concise, factual, and cite specific numbers from the context.
"""


class Retriever:
    """RAG retriever that wraps `VectorStore` and an OpenRouter LLM."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vs = vector_store

    def answer(
        self,
        query: str,
        top_k: int = cfg.RAG_TOP_K,
        chat_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Retrieve relevant chunks and synthesise a grounded LLM answer.

        Args:
            query:        The user's question.
            top_k:        How many chunks to retrieve.
            chat_history: Optional previous turns for multi-turn context.

        Returns:
            Tuple of (answer_text, list_of_retrieved_chunks).
        """
        chunks = self.vs.search(query, top_k=top_k)

        if not chunks:
            return (
                "I don't have enough information in the fetched dataset to answer that.",
                [],
            )

        # Build context block
        context_lines: list[str] = []
        for i, c in enumerate(chunks, 1):
            meta  = c.get("metadata", {})
            label = (
                f"[{i}] Source={meta.get('source','?').upper()} "
                f"Ticker={meta.get('ticker','?')} "
                f"Date={meta.get('date','?')}"
            )
            context_lines.append(f"{label}\n{c['text']}")

        context = "\n\n".join(context_lines)

        # Build messages
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
        ]

        if chat_history:
            messages.extend(chat_history[-6:])   # keep last 3 turns

        messages.append(
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {query}"
                ),
            }
        )

        if not cfg.OPENROUTER_API_KEY:
            # Fallback: return raw context when no key is configured
            answer = "⚠️ No OpenRouter API key set. Raw context:\n\n" + context
            return answer, chunks

        try:
            resp = _llm.chat.completions.create(
                model=cfg.OPENROUTER_MODEL,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=512,
                temperature=0.2,
            )
            answer = resp.choices[0].message.content.strip()
        except Exception as exc:  # noqa: BLE001
            answer = f"LLM error: {exc}\n\nRaw context:\n{context}"

        return answer, chunks