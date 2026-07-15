"""
loader.py
---------
Handles ingestion of the knowledge base: loading raw documents (PDF or TXT)
from disk and splitting them into retrieval-friendly chunks.

This module is intentionally decoupled from the vector store and chatbot
logic so that the ingestion strategy (loaders, splitters, chunk sizing) can
evolve independently.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class KnowledgeBaseError(Exception):
    """Raised when the knowledge base cannot be loaded or is invalid."""


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for splitting documents into chunks."""

    chunk_size: int = 800
    chunk_overlap: int = 120
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def _load_single_file(file_path: Path) -> List[Document]:
    """
    Load a single PDF or TXT file into a list of LangChain Document objects.

    Each Document is tagged with normalized metadata (source filename and
    page number) so citations can be generated later in the pipeline.

    Raises:
        KnowledgeBaseError: if the file is missing, empty, unreadable, or
            of an unsupported type.
    """
    if not file_path.exists():
        raise KnowledgeBaseError(f"File not found: {file_path}")

    if file_path.stat().st_size == 0:
        raise KnowledgeBaseError(f"File is empty: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise KnowledgeBaseError(
            f"Unsupported file type '{suffix}' for {file_path.name}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
        else:
            loader = TextLoader(str(file_path), encoding="utf-8")
            docs = loader.load()
    except Exception as exc:  # noqa: BLE001 - surfaced as a domain error
        raise KnowledgeBaseError(
            f"Failed to parse '{file_path.name}'. The file may be corrupted "
            f"or in an unsupported format. Details: {exc}"
        ) from exc

    if not docs:
        raise KnowledgeBaseError(f"No extractable content found in {file_path.name}")

    normalized_docs: List[Document] = []
    for i, doc in enumerate(docs):
        page_number = doc.metadata.get("page", i)
        doc.metadata.update(
            {
                "source": file_path.name,
                "page": int(page_number) + 1 if isinstance(page_number, int) else page_number,
            }
        )
        normalized_docs.append(doc)

    logger.info("Loaded %d page(s)/section(s) from %s", len(normalized_docs), file_path.name)
    return normalized_docs


def load_knowledge_base(data_dir: str | os.PathLike) -> List[Document]:
    """
    Load every supported document found inside `data_dir`.

    Args:
        data_dir: Directory containing knowledge-base source files.

    Returns:
        A flat list of Document objects, one per page/section, across all
        files found in the directory.

    Raises:
        KnowledgeBaseError: if the directory doesn't exist or contains no
            supported files.
    """
    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        raise KnowledgeBaseError(f"Knowledge base directory not found: {data_path}")

    files = sorted(
        p for p in data_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise KnowledgeBaseError(
            f"No PDF or TXT files found in '{data_path}'. Add a knowledge base "
            f"document before starting the app."
        )

    all_docs: List[Document] = []
    for file_path in files:
        all_docs.extend(_load_single_file(file_path))

    return all_docs


def split_documents(
    documents: List[Document], config: ChunkingConfig | None = None
) -> List[Document]:
    """
    Split loaded documents into overlapping chunks suitable for embedding.

    Each resulting chunk keeps the parent document's metadata and gains a
    `chunk_id` (index within its source page) used later for citations.

    Args:
        documents: Documents produced by `load_knowledge_base`.
        config: Optional chunking configuration override.

    Returns:
        A list of chunked Document objects.

    Raises:
        KnowledgeBaseError: if splitting yields zero chunks (e.g. all input
            documents were effectively empty after whitespace stripping).
    """
    cfg = config or ChunkingConfig()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=list(cfg.separators),
    )

    chunks = splitter.split_documents(documents)
    chunks = [c for c in chunks if c.page_content.strip()]

    if not chunks:
        raise KnowledgeBaseError(
            "Document splitting produced zero usable chunks. The source "
            "file(s) may contain no readable text."
        )

    # Assign a stable, human-readable chunk id per source document.
    per_source_counter: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        per_source_counter[source] = per_source_counter.get(source, 0) + 1
        chunk.metadata["chunk_id"] = per_source_counter[source]

    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
