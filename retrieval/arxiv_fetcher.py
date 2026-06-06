"""Arxiv paper fetcher — returns raw paper dicts for downstream indexing."""
import arxiv
from config.settings import settings


def fetch_papers(query: str, max_results: int | None = None) -> list[dict]:
    limit = max_results or settings.arxiv_max_results
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=limit, sort_by=arxiv.SortCriterion.Relevance)
    papers = []
    for result in client.results(search):
        papers.append({
            "arxiv_id": result.entry_id.split("/")[-1],
            "title": result.title,
            "abstract": result.summary,
            "authors": [a.name for a in result.authors],
            "categories": result.categories,
            "published": result.published.isoformat() if result.published else None,
            "url": result.entry_id,
        })
    return papers
