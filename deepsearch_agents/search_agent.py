"""Search Agent — fetches papers from Arxiv, upserts to Qdrant, runs vector search."""
from __future__ import annotations

import json
import time

from agents import Agent, function_tool

from config.settings import settings
from observability.metrics import agent_calls_total, retrieval_duration_seconds, tool_calls_total
from retrieval.arxiv_fetcher import fetch_papers
from retrieval.citation_graph import get_cited_papers, upsert_paper
from retrieval.reranker import rerank
from retrieval.vector_store import upsert_papers, vector_search


@function_tool
def search_arxiv(query: str, max_results: int = 5) -> str:
    """Search Arxiv for papers matching the query. Returns JSON list of paper metadata."""
    tool_calls_total.labels(tool_name="search_arxiv", status="started").inc()
    t0 = time.perf_counter()
    try:
        papers = fetch_papers(query, max_results=max_results)
        upsert_papers(papers)
        for p in papers:
            upsert_paper(p["arxiv_id"], p["title"], p["abstract"])
        tool_calls_total.labels(tool_name="search_arxiv", status="success").inc()
        return json.dumps(papers, ensure_ascii=False)
    except Exception as e:
        tool_calls_total.labels(tool_name="search_arxiv", status="error").inc()
        return f"ERROR: {e}"
    finally:
        retrieval_duration_seconds.labels(retrieval_type="arxiv").observe(
            time.perf_counter() - t0
        )


@function_tool
def semantic_search(query: str, top_k: int = 10) -> str:
    """Vector search over indexed papers. Returns reranked JSON list."""
    tool_calls_total.labels(tool_name="semantic_search", status="started").inc()
    t0 = time.perf_counter()
    try:
        candidates = vector_search(query, top_k=top_k)
        ranked = rerank(query, candidates, top_k=settings.top_k_rerank)
        tool_calls_total.labels(tool_name="semantic_search", status="success").inc()
        return json.dumps(ranked, ensure_ascii=False)
    except Exception as e:
        tool_calls_total.labels(tool_name="semantic_search", status="error").inc()
        return f"ERROR: {e}"
    finally:
        retrieval_duration_seconds.labels(retrieval_type="vector+rerank").observe(
            time.perf_counter() - t0
        )


@function_tool
def citation_lookup(arxiv_id: str, hops: int = 2) -> str:
    """Traverse citation graph for a paper. Returns JSON list of cited papers."""
    tool_calls_total.labels(tool_name="citation_lookup", status="started").inc()
    t0 = time.perf_counter()
    try:
        cited = get_cited_papers(arxiv_id, hops=hops)
        tool_calls_total.labels(tool_name="citation_lookup", status="success").inc()
        return json.dumps(cited, ensure_ascii=False)
    except Exception as e:
        tool_calls_total.labels(tool_name="citation_lookup", status="error").inc()
        return f"ERROR: {e}"
    finally:
        retrieval_duration_seconds.labels(retrieval_type="citation_graph").observe(
            time.perf_counter() - t0
        )


search_agent = Agent(
    name="SearchAgent",
    model=settings.worker_model,
    instructions=(
        "You are a scientific literature search specialist. "
        "Given a research query, use search_arxiv to fetch papers, "
        "then semantic_search to retrieve semantically related papers from the index, "
        "and citation_lookup to find structurally related papers via citation graph. "
        "Return a concise JSON summary: list of objects with title, arxiv_id, abstract (first 300 chars), "
        "and source (arxiv/vector/citation)."
    ),
    tools=[search_arxiv, semantic_search, citation_lookup],
)
