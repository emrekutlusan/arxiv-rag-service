"""RAG engine: embed → retrieve → generate.

WHY lazy imports inside __init__: importing this module must not trigger
torch/sentence-transformers. Tests and CI import RAGEngine as a type
without ever instantiating it, so ML packages are never needed in CI.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SearchResult:
    text: str
    source: str   # arXiv paper title + id
    score: float  # cosine similarity proxy (0–1)


class RAGEngine:
    def __init__(
        self,
        collection_name: str = "papers",
        db_path: str = "./chroma_db",
        embed_model: str = "all-MiniLM-L6-v2",
        gen_model: str = "google/flan-t5-base",
    ) -> None:
        # WHY deferred: heavy deps only materialise at runtime, not import time
        import chromadb
        from sentence_transformers import SentenceTransformer

        # WHY all-MiniLM-L6-v2: 384-dim, CPU-fast, strong semantic quality
        self._embedder = SentenceTransformer(embed_model)
        # WHY direct model instead of pipeline: transformers v5 dropped
        # text2text-generation from the named task registry; AutoModel works
        # across versions and makes the seq2seq call explicit.
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(gen_model)
        self._gen_model = AutoModelForSeq2SeqLM.from_pretrained(gen_model)
        client = chromadb.PersistentClient(path=db_path)
        self._collection = client.get_or_create_collection(collection_name)

    def retrieve(self, query: str, k: int = 5) -> list[SearchResult]:
        embedding = self._embedder.encode(query).tolist()
        n = min(k, self._collection.count() or 1)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(
                text=doc,
                source=meta.get("source", "unknown"),
                # ChromaDB returns L2 distance; convert to similarity proxy
                score=round(1.0 - dist, 4),
            )
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def ask(self, question: str, k: int = 5) -> dict:
        hits = self.retrieve(question, k=k)
        context = "\n\n".join(h.text for h in hits)
        prompt = (
            "Answer the question concisely using only the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\nAnswer:"
        )
        import torch

        inputs = self._tokenizer(
            prompt, return_tensors="pt", max_length=512, truncation=True
        )
        with torch.no_grad():
            outputs = self._gen_model.generate(**inputs, max_new_tokens=200)
        generated = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        # dict.fromkeys preserves insertion order while deduplicating
        citations = list(dict.fromkeys(h.source for h in hits))
        return {
            "answer": generated,
            "citations": citations,
            "chunks_used": len(hits),
        }
