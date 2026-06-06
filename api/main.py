"""FastAPI application — exposes /research endpoint and /metrics."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from deepsearch_agents.planner_agent import run_research
from observability.metrics import metrics_response, research_requests_total


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up: ensure Qdrant collection exists
    try:
        from retrieval.vector_store import ensure_collection
        ensure_collection()
    except Exception:
        pass  # non-fatal — collection created on first upsert
    yield


app = FastAPI(
    title="DeepSearch-Agent",
    description="Multi-agent scientific research system with Red-Blue adversarial critique",
    version="0.1.0",
    lifespan=lifespan,
)


class ResearchRequest(BaseModel):
    query: str
    max_papers: int = 5


class ResearchResponse(BaseModel):
    query: str
    report: str
    elapsed_seconds: float


@app.post("/research", response_model=ResearchResponse)
async def research(req: ResearchRequest) -> ResearchResponse:
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    t0 = time.perf_counter()
    try:
        report = await run_research(req.query)
        research_requests_total.labels(status="success").inc()
        return ResearchResponse(
            query=req.query,
            report=report,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
    except Exception as e:
        research_requests_total.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def metrics():
    data, content_type = metrics_response()
    return Response(content=data, media_type=content_type)


@app.get("/health")
async def health():
    return {"status": "ok"}
