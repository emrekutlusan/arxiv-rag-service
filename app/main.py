"""FastAPI application.

WHY dependency injection for engine: tests call
    app.dependency_overrides[get_engine] = lambda: FakeEngine()
so the entire HTTP + metrics layer is exercised without loading ML models.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel
from starlette.responses import Response

from app.engine import RAGEngine

# WHY module-level: Prometheus metrics must be singletons; re-registering
# the same name raises a ValueError at import time.
_request_count = Counter(
    "rag_requests_total",
    "Total /ask requests",
    ["status"],
)
_request_latency = Histogram(
    "rag_request_latency_seconds",
    "End-to-end latency of /ask requests",
)

_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    """FastAPI dependency — swappable via app.dependency_overrides in tests."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    return _engine  # type: ignore[return-value]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    # WHY env guard: CI sets RAG_SKIP_INIT=1 to skip loading 2 GB of models
    if os.getenv("RAG_SKIP_INIT") != "1":
        _engine = RAGEngine()
    yield
    _engine = None


app = FastAPI(title="arXiv RAG Service", version="0.1.0", lifespan=lifespan)


# ---------- schemas ----------


class AskRequest(BaseModel):
    question: str
    k: int = 5


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    chunks_used: int


# ---------- endpoints ----------


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    """Prometheus scrape endpoint — exposed in docker-compose."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    engine: Annotated[RAGEngine, Depends(get_engine)],
) -> AskResponse:
    t0 = time.perf_counter()
    try:
        result = engine.ask(body.question, k=body.k)
        _request_count.labels(status="success").inc()
        return AskResponse(**result)
    except Exception as exc:
        _request_count.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _request_latency.observe(time.perf_counter() - t0)
