"""Pure text chunking — zero ML dependencies.

WHY this is its own module: CI can test chunking logic without downloading
torch or sentence-transformers (~2 GB). Keep all heavy imports out of here.
"""
from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping word-level windows.

    WHY overlap: a sentence straddling a chunk boundary would be silently
    dropped from retrieval. Overlap ensures every sentence appears fully
    in at least one chunk.
    """
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def make_chunks_with_metadata(
    text: str,
    source: str,
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[dict]:
    """Return chunks paired with source metadata ready for ChromaDB upsert."""
    return [
        {"text": chunk, "source": source, "chunk_index": i}
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap))
    ]
