"""Neo4j citation graph — store papers and multi-hop citation traversal."""
from __future__ import annotations

from neo4j import GraphDatabase

from config.settings import settings

_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            settings.neo4j_url,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _driver


def upsert_paper(arxiv_id: str, title: str, abstract: str) -> None:
    with _get_driver().session() as session:
        session.run(
            "MERGE (p:Paper {arxiv_id: $aid}) "
            "SET p.title = $title, p.abstract = $abstract",
            aid=arxiv_id,
            title=title,
            abstract=abstract,
        )


def add_citation(from_id: str, to_id: str) -> None:
    with _get_driver().session() as session:
        session.run(
            "MATCH (a:Paper {arxiv_id: $from_id}), (b:Paper {arxiv_id: $to_id}) "
            "MERGE (a)-[:CITES]->(b)",
            from_id=from_id,
            to_id=to_id,
        )


def get_cited_papers(arxiv_id: str, hops: int = 2) -> list[dict]:
    """Return papers reachable within `hops` citation steps."""
    with _get_driver().session() as session:
        result = session.run(
            f"MATCH (p:Paper {{arxiv_id: $aid}})-[:CITES*1..{hops}]->(cited:Paper) "
            "RETURN DISTINCT cited.arxiv_id AS arxiv_id, cited.title AS title, "
            "cited.abstract AS abstract",
            aid=arxiv_id,
        )
        return [dict(r) for r in result]


def close() -> None:
    global _driver
    if _driver:
        _driver.close()
        _driver = None
