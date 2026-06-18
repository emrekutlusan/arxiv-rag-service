"""Fetch arXiv abstracts and load them into ChromaDB.

WHY abstracts only: full PDF parsing (pdfminer / pymupdf) adds a
large dependency for marginal benefit — abstracts are dense summaries
that cover the paper's contribution and method, enough for RAG demos.
"""
from __future__ import annotations

import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import chromadb
from sentence_transformers import SentenceTransformer

from app.chunker import make_chunks_with_metadata

ARXIV_API = "http://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom"}

# Three complementary queries to get diverse ViT / segmentation coverage
_QUERIES = [
    "vision transformer image segmentation",
    "ViT semantic segmentation attention",
    "transformer panoptic instance segmentation",
]
_MAX_PER_QUERY = 7  # ~15-20 papers total after dedup


def fetch_arxiv(query: str, max_results: int = _MAX_PER_QUERY) -> list[dict]:
    """Return [{id, title, abstract}] from the arXiv Atom API."""
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "max_results": max_results,
            "sortBy": "relevance",
        }
    )
    url = f"{ARXIV_API}?{params}"
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        root = ET.fromstring(resp.read())

    papers = []
    for entry in root.findall("atom:entry", _NS):
        arxiv_id = (
            entry.findtext("atom:id", namespaces=_NS, default="") or ""
        ).split("/")[-1]
        title = (entry.findtext("atom:title", namespaces=_NS, default="") or "").strip()
        abstract = (entry.findtext("atom:summary", namespaces=_NS, default="") or "").strip()
        if arxiv_id and abstract:
            papers.append({"id": arxiv_id, "title": title, "abstract": abstract})
    return papers


def ingest(db_path: str = "./chroma_db", collection_name: str = "papers") -> int:
    """Fetch papers, chunk, embed, upsert into ChromaDB. Returns chunk count."""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(collection_name)

    seen: set[str] = set()
    total_chunks = 0

    for query in _QUERIES:
        papers = fetch_arxiv(query)
        time.sleep(3)  # WHY: arXiv asks for ≥3 s between requests

        for paper in papers:
            if paper["id"] in seen:
                continue
            seen.add(paper["id"])

            source = f"{paper['title']} [{paper['id']}]"
            chunks = make_chunks_with_metadata(paper["abstract"], source=source)

            embeddings = embedder.encode([c["text"] for c in chunks]).tolist()
            collection.upsert(
                ids=[f"{paper['id']}_c{c['chunk_index']}" for c in chunks],
                embeddings=embeddings,
                documents=[c["text"] for c in chunks],
                metadatas=[
                    {"source": c["source"], "chunk_index": c["chunk_index"]}
                    for c in chunks
                ],
            )
            total_chunks += len(chunks)
            print(f"  + {paper['title'][:65]}  ({len(chunks)} chunks)")

    print(f"\nDone — {len(seen)} papers, {total_chunks} chunks → {collection_name!r}")
    return total_chunks


if __name__ == "__main__":
    ingest()
