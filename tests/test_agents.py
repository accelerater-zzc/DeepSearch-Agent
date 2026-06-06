"""Unit tests — mock external dependencies so tests run without infra."""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── Retrieval layer ────────────────────────────────────────────────────────────

def test_reranker_sorts_by_score():
    from retrieval.reranker import rerank

    candidates = [
        {"title": "Paper A", "abstract": "About cats"},
        {"title": "Paper B", "abstract": "About dogs"},
        {"title": "Paper C", "abstract": "About quantum computing"},
    ]
    with patch("retrieval.reranker._get_model") as mock_model:
        mock_model.return_value.predict.return_value = [0.3, 0.9, 0.1]
        result = rerank("dog research", candidates, top_k=2)

    assert len(result) == 2
    assert result[0]["title"] == "Paper B"
    assert result[0]["rerank_score"] == pytest.approx(0.9)


def test_reranker_empty_candidates():
    from retrieval.reranker import rerank
    assert rerank("query", []) == []


def test_fetch_papers_returns_list():
    from retrieval.arxiv_fetcher import fetch_papers

    mock_result = MagicMock()
    mock_result.entry_id = "https://arxiv.org/abs/2401.00001"
    mock_result.title = "Test Paper"
    mock_result.summary = "Abstract text"
    mock_result.authors = [MagicMock(name="Author A")]
    mock_result.categories = ["cs.AI"]
    mock_result.published = None

    with patch("retrieval.arxiv_fetcher.arxiv.Client") as MockClient:
        MockClient.return_value.results.return_value = iter([mock_result])
        papers = fetch_papers("test query", max_results=1)

    assert len(papers) == 1
    assert papers[0]["title"] == "Test Paper"
    assert papers[0]["arxiv_id"] == "2401.00001"


# ── Agent tool functions (test underlying logic, not the FunctionTool wrapper) ──

def test_search_arxiv_logic():
    """Test the arxiv fetch + upsert pipeline that search_arxiv tool calls."""
    from retrieval.arxiv_fetcher import fetch_papers

    mock_result = MagicMock()
    mock_result.entry_id = "https://arxiv.org/abs/2401.99999"
    mock_result.title = "Mock Paper"
    mock_result.summary = "Mock abstract"
    mock_result.authors = []
    mock_result.categories = ["cs.LG"]
    mock_result.published = None

    with patch("retrieval.arxiv_fetcher.arxiv.Client") as MockClient:
        MockClient.return_value.results.return_value = iter([mock_result])
        papers = fetch_papers("mock query", max_results=1)

    assert len(papers) == 1
    assert papers[0]["arxiv_id"] == "2401.99999"
    assert papers[0]["title"] == "Mock Paper"


def test_citation_lookup_error_handling():
    """Test that Neo4j errors propagate from citation_graph."""
    from retrieval.citation_graph import get_cited_papers

    with patch("retrieval.citation_graph._get_driver", side_effect=Exception("neo4j down")):
        with pytest.raises(Exception, match="neo4j down"):
            get_cited_papers("2401.00001", hops=1)


# ── API layer ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_research_endpoint_success():
    from httpx import AsyncClient, ASGITransport
    from api.main import app

    mock_report = "# Research Report\nSome findings."
    with patch("api.main.run_research", new_callable=AsyncMock, return_value=mock_report):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/research", json={"query": "transformers attention mechanism"})

    assert response.status_code == 200
    body = response.json()
    assert body["report"] == mock_report
    assert body["query"] == "transformers attention mechanism"


@pytest.mark.asyncio
async def test_research_endpoint_empty_query():
    from httpx import AsyncClient, ASGITransport
    from api.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/research", json={"query": "   "})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_health_endpoint():
    from httpx import AsyncClient, ASGITransport
    from api.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_metrics_endpoint():
    from httpx import AsyncClient, ASGITransport
    from api.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert b"deepsearch_research_requests_total" in response.content


# ── Planner pipeline ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_research_pipeline():
    from deepsearch_agents.planner_agent import run_research

    mock_result = MagicMock()
    mock_result.final_output = "Final research report"

    with patch("deepsearch_agents.planner_agent.Runner.run", new_callable=AsyncMock, return_value=mock_result):
        report = await run_research("what is RAG?")

    assert report == "Final research report"


@pytest.mark.asyncio
async def test_run_research_increments_metrics():
    from deepsearch_agents.planner_agent import run_research
    from observability.metrics import agent_calls_total

    mock_result = MagicMock()
    mock_result.final_output = "Report"

    before = agent_calls_total.labels(agent_name="PlannerAgent")._value.get()

    with patch("deepsearch_agents.planner_agent.Runner.run", new_callable=AsyncMock, return_value=mock_result):
        await run_research("test query")

    after = agent_calls_total.labels(agent_name="PlannerAgent")._value.get()
    assert after > before
