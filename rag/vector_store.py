"""
rag/vector_store.py
───────────────────
Builds and queries an in-memory FAISS vector index over the RAG chunks
produced by `chunker.py`.

Uses `sentence-transformers` for embedding (no external API cost).
"""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rich.console import Console

from config import cfg

console = Console()


class VectorStore:
    """
    Thin wrapper around a FAISS flat L2 index.

    Attributes:
        model:    SentenceTransformer used to embed texts.
        index:    FAISS IndexFlatL2 containing chunk embeddings.
        chunks:   Original chunk dicts parallel to the index rows.
    """

    def __init__(self, model_name: str = cfg.EMBEDDING_MODEL) -> None:
        console.log(f"Loading embedding model [bold]{model_name}[/bold]…")
        self.model  = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: list[dict[str, Any]] = []

    # ── Build ────────────────────────────────────────────────────────────────

    def build(self, chunks: list[dict[str, Any]]) -> None:
        """
        Embed all chunks and populate the FAISS index.

        Args:
            chunks: List of chunk dicts (must have a "text" key).
        """
        if not chunks:
            console.log("[yellow]No chunks provided — vector store is empty[/yellow]")
            return

        self.chunks = chunks
        texts       = [c["text"] for c in chunks]

        console.log(f"Embedding {len(texts)} chunks…")
        embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=64)
        embeddings = np.array(embeddings, dtype="float32")

        dim         = embeddings.shape[1]
        self.index  = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)  # type: ignore[arg-type]

        console.log(
            f"[green]✓[/green] FAISS index built — "
            f"{self.index.ntotal} vectors, dim={dim}"
        )

    # ── Query ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = cfg.RAG_TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks for a query string.

        Args:
            query:  User query text.
            top_k:  Number of chunks to return.

        Returns:
            List of chunk dicts ordered by relevance (closest first).
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        q_vec = self.model.encode([query], show_progress_bar=False)
        q_vec = np.array(q_vec, dtype="float32")

        distances, indices = self.index.search(q_vec, top_k)  # type: ignore[arg-type]

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx].copy()
            chunk["_score"] = float(dist)
            results.append(chunk)

        return results