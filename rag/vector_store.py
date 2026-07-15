"""
vector_store.py
----------------
Wraps FAISS + HuggingFace embeddings behind a small, testable interface.

Responsible for:
- Building embeddings with sentence-transformers/all-MiniLM-L6-v2
- Creating / persisting / loading a local FAISS index
- Similarity search with relevance scores for citation + debugging UI
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class VectorStoreError(Exception):
    """Raised when embedding creation or FAISS operations fail."""


class EmbeddingStatus:
    """Simple status object surfaced to the UI's system status panel."""

    def __init__(self) -> None:
        self.is_ready: bool = False
        self.model_name: str = EMBEDDING_MODEL_NAME
        self.load_time_seconds: float | None = None
        self.error: str | None = None


def get_embedding_model(status: EmbeddingStatus | None = None) -> HuggingFaceEmbeddings:
    """
    Instantiate the sentence-transformers embedding model.

    Args:
        status: Optional status tracker updated in place for the UI.

    Raises:
        VectorStoreError: if the embedding model fails to load (e.g. no
            internet access on first run, corrupted cache, etc).
    """
    start = time.perf_counter()
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        # Cheap sanity check that the model actually works end-to-end.
        embeddings.embed_query("healthcheck")
    except Exception as exc:  # noqa: BLE001
        if status is not None:
            status.is_ready = False
            status.error = str(exc)
        raise VectorStoreError(
            f"Failed to load embedding model '{EMBEDDING_MODEL_NAME}'. "
            f"Details: {exc}"
        ) from exc

    if status is not None:
        status.is_ready = True
        status.load_time_seconds = round(time.perf_counter() - start, 2)
        status.error = None

    return embeddings


def build_vector_store(
    chunks: List[Document], embeddings: HuggingFaceEmbeddings
) -> FAISS:
    """
    Build an in-memory FAISS index from document chunks.

    Raises:
        VectorStoreError: if `chunks` is empty or FAISS indexing fails.
    """
    if not chunks:
        raise VectorStoreError("Cannot build a vector store from zero chunks.")

    try:
        store = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"FAISS index creation failed: {exc}") from exc

    logger.info("Built FAISS index with %d vectors", store.index.ntotal)
    return store


def save_vector_store(store: FAISS, persist_dir: str | Path) -> None:
    """Persist the FAISS index to disk for reuse across sessions."""
    path = Path(persist_dir)
    path.mkdir(parents=True, exist_ok=True)
    try:
        store.save_local(str(path))
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"Failed to save FAISS index to {path}: {exc}") from exc
    logger.info("Persisted FAISS index to %s", path)


def load_vector_store(
    persist_dir: str | Path, embeddings: HuggingFaceEmbeddings
) -> FAISS | None:
    """
    Load a previously persisted FAISS index, if one exists.

    Returns:
        The loaded FAISS store, or None if no persisted index is found.
    """
    path = Path(persist_dir)
    index_file = path / "index.faiss"
    if not index_file.exists():
        return None

    try:
        store = FAISS.load_local(
            str(path), embeddings, allow_dangerous_deserialization=True
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load persisted FAISS index (%s); rebuilding.", exc)
        return None

    logger.info("Loaded persisted FAISS index from %s", path)
    return store


def similarity_search_with_scores(
    store: FAISS, query: str, k: int = 4
) -> List[Tuple[Document, float]]:
    """
    Run similarity search and return (document, similarity_score) pairs.

    FAISS returns L2 distance by default via LangChain's wrapper; we convert
    it to a normalized 0-1 "confidence-like" score for a friendlier UI,
    without pretending it's a calibrated probability.

    Raises:
        VectorStoreError: if the store is empty or the search call fails.
    """
    if store.index.ntotal == 0:
        raise VectorStoreError("Vector store is empty — nothing to search.")

    try:
        results = store.similarity_search_with_score(query, k=k)
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"Similarity search failed: {exc}") from exc

    # Convert distance -> a bounded, higher-is-better display score.
    scored: List[Tuple[Document, float]] = []
    for doc, distance in results:
        display_score = 1.0 / (1.0 + float(distance))
        scored.append((doc, round(display_score, 4)))

    return scored
