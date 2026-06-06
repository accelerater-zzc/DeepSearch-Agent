"""CrossEncoder reranker — re-score (query, passage) pairs for precision."""
from __future__ import annotations

from config.settings import settings

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(settings.cross_encoder_model)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
    """Score each candidate against the query and return top_k sorted by score."""
    if not candidates:
        return []
    model = _get_model()
    pairs = [(query, f"{c.get('title', '')}\n{c.get('abstract', '')}") for c in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    k = top_k or settings.top_k_rerank
    return [{"rerank_score": float(s), **c} for s, c in ranked[:k]]
