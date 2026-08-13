End-to-end local RAG system for question answering over arXiv computer vision papers

User -> FastAPI -> Sentence Transformer -> ChromeDB -> Relevant passages -> FLAN-T5 -> Cited answer

Features: Fully local inference, Semantic retrieval, Citation-aware answers, FastAPI REST API, Docker, Prometheus/Grafana, CI with GitHub Actions, pytest

Evaluation : Recall@k

