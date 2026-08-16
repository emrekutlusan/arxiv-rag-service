"""Bulk-ingest ~400 cs.CV abstracts into ChromaDB for a realistic eval corpus.

WHY this exists alongside ingest.py: ingest.py is the small, narrated demo
loader (3 topic queries, ~20 papers). This script scales the corpus so that
retrieving top-5 is no longer a sixth of everything. It also GUARANTEES the
21 original eval-gold papers are present (via id_list), so recall@k stays
comparable to the small-corpus run.

Abstracts only — the project deliberately avoids PDF parsing; the goal here is
a bigger, more discriminative retrieval corpus, not deeper documents.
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

# The 21 gold papers the 41-query eval was authored against — must be present.
GOLD_IDS = [
    "2206.10552", "2209.08575", "2201.05920", "1909.06684", "2408.12957",
    "2508.05065", "2102.06191", "2203.07908", "2010.01177", "1302.3900",
    "2210.12852", "2310.06848", "1911.08877", "2302.11184", "2310.05572",
    "2306.06753", "2309.13578", "2004.02307", "2102.08009", "2011.11964",
    "2108.09522",
]

TARGET_CATEGORY = "cat:cs.CV"
PAGE_SIZE = 100
N_PAGES = 5            # 5 x 100 = up to 500 category papers
SLEEP_SECONDS = 3.0    # arXiv asks for >=3s between requests


def _parse_entries(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    papers = []
    for entry in root.findall("atom:entry", _NS):
        arxiv_id = (entry.findtext("atom:id", namespaces=_NS, default="") or "").split("/")[-1]
        title = (entry.findtext("atom:title", namespaces=_NS, default="") or "").strip().replace("\n", " ")
        abstract = (entry.findtext("atom:summary", namespaces=_NS, default="") or "").strip()
        if arxiv_id and abstract:
            papers.append({"id": arxiv_id, "title": title, "abstract": abstract})
    return papers


def fetch_by_ids(ids: list[str]) -> list[dict]:
    params = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    with urllib.request.urlopen(f"{ARXIV_API}?{params}") as resp:  # noqa: S310
        return _parse_entries(resp.read())


def fetch_category(page: int) -> list[dict]:
    params = urllib.parse.urlencode({
        "search_query": TARGET_CATEGORY,
        "start": page * PAGE_SIZE,
        "max_results": PAGE_SIZE,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    with urllib.request.urlopen(f"{ARXIV_API}?{params}") as resp:  # noqa: S310
        return _parse_entries(resp.read())


def collect_papers() -> list[dict]:
    by_id: dict[str, dict] = {}

    # 1) guaranteed gold papers
    for p in fetch_by_ids(GOLD_IDS):
        by_id[p["id"].split("v")[0]] = p
    print(f"gold papers fetched: {len(by_id)}")
    time.sleep(SLEEP_SECONDS)

    # 2) bulk cs.CV pages
    for page in range(N_PAGES):
        try:
            batch = fetch_category(page)
        except Exception as exc:  # network hiccups shouldn't abort the whole run
            print(f"  page {page} failed: {exc}")
            time.sleep(SLEEP_SECONDS)
            continue
        for p in batch:
            by_id.setdefault(p["id"].split("v")[0], p)
        print(f"  page {page}: +{len(batch)} fetched, {len(by_id)} unique so far")
        time.sleep(SLEEP_SECONDS)

    return list(by_id.values())


def reindex(papers: list[dict], db_path: str = "./chroma_db", collection: str = "papers") -> None:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    # WHY delete+recreate: guarantees the reported counts reflect exactly this run
    try:
        client.delete_collection(collection)
    except Exception:
        pass
    col = client.get_or_create_collection(collection)

    total_chunks = 0
    ids, docs, metas = [], [], []
    for paper in papers:
        source = f"{paper['title']} [{paper['id']}]"
        chunks = make_chunks_with_metadata(paper["abstract"], source=source)
        for c in chunks:
            ids.append(f"{paper['id']}_c{c['chunk_index']}")
            docs.append(c["text"])
            metas.append({"source": c["source"], "chunk_index": c["chunk_index"]})
        total_chunks += len(chunks)

    # embed + upsert in batches to bound memory
    B = 256
    for i in range(0, len(docs), B):
        emb = embedder.encode(docs[i : i + B]).tolist()
        col.upsert(ids=ids[i : i + B], embeddings=emb, documents=docs[i : i + B], metadatas=metas[i : i + B])
        print(f"  indexed {min(i + B, len(docs))}/{len(docs)} chunks")

    print(f"\nFINAL: {len(papers)} papers, {total_chunks} chunks -> {collection!r}")


if __name__ == "__main__":
    papers = collect_papers()
    reindex(papers)
