"""Retrieval evaluation: recall@k.

WHY recall@k: checks whether the correct source paper appears in the
top-k retrieved chunks. It is fast, deterministic, and requires no LLM
judge — easy to defend in an interview ("I measured retrieval quality
independently of generation quality").
"""
from __future__ import annotations

from app.engine import RAGEngine

# Each tuple: (question, substring expected in at least one retrieved source).
# WHY grounded in actual DB: recall@k only makes sense if the expected paper
# is in the collection — we verified these against the ingested source list.
EVAL_SET: list[tuple[str, str]] = [
    ("What is the Vicinity Vision Transformer?", "Vicinity Vision Transformer"),
    ("How is Vision Transformer applied to biomedical image segmentation?", "ViTBIS"),
    ("What is efficient panoptic segmentation?", "EfficientPS"),
    ("How does SegNeXt redesign convolutional attention for semantic segmentation?", "SegNeXt"),
    ("What does the survey say about image segmentation in the foundation model era?", "Foundation Model"),
]


def recall_at_k(engine: RAGEngine, k: int = 5) -> float:
    """Fraction of eval questions where the expected source is in top-k results."""
    hits = sum(
        any(expected.lower() in r.source.lower() for r in engine.retrieve(q, k=k))
        for q, expected in EVAL_SET
    )
    return hits / len(EVAL_SET)


if __name__ == "__main__":
    engine = RAGEngine()
    for k in (1, 3, 5):
        score = recall_at_k(engine, k=k)
        print(f"recall@{k}: {score:.2f}  ({int(score * len(EVAL_SET))}/{len(EVAL_SET)})")
