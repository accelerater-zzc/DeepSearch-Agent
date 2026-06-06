"""Qdrant vector store — upsert and semantic search over paper abstracts."""
from __future__ import annotations

import hashlib
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config.settings import settings

_client: QdrantClient | None = None
_openai: OpenAI | None = None

EMBED_MODEL = "text-embedding-3-small"
VECTOR_DIM = 1536


def _get_qdrant() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url)
    return _client


def _get_openai() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=settings.openai_api_key)
    return _openai


def ensure_collection() -> None:
    q = _get_qdrant()
    existing = {c.name for c in q.get_collections().collections}
    if settings.qdrant_collection not in existing:
        q.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )


def _embed(text: str) -> list[float]:
    resp = _get_openai().embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding


def upsert_papers(papers: list[dict]) -> None:
    ensure_collection()
    q = _get_qdrant()
    points = []
    for p in papers:
        text = f"{p['title']}\n{p['abstract']}"
        vec = _embed(text)
        uid = int(hashlib.md5(p["arxiv_id"].encode()).hexdigest()[:8], 16)
        points.append(PointStruct(id=uid, vector=vec, payload=p))
    q.upsert(collection_name=settings.qdrant_collection, points=points)


def vector_search(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    ensure_collection()
    q = _get_qdrant()
    k = top_k or settings.top_k_retrieval
    vec = _embed(query)
    hits = q.search(collection_name=settings.qdrant_collection, query_vector=vec, limit=k)
    return [{"score": h.score, **h.payload} for h in hits]
