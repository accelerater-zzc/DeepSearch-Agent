"""Prometheus metrics registry for DeepSearch-Agent."""
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

research_requests_total = Counter(
    "deepsearch_research_requests_total",
    "Total research requests received",
    ["status"],
)

agent_calls_total = Counter(
    "deepsearch_agent_calls_total",
    "Total agent invocations",
    ["agent_name"],
)

tool_calls_total = Counter(
    "deepsearch_tool_calls_total",
    "Total tool calls made by agents",
    ["tool_name", "status"],
)

request_duration_seconds = Histogram(
    "deepsearch_request_duration_seconds",
    "End-to-end request latency",
    buckets=[0.5, 1, 2, 5, 10, 30, 60],
)

retrieval_duration_seconds = Histogram(
    "deepsearch_retrieval_duration_seconds",
    "Retrieval step latency",
    ["retrieval_type"],
    buckets=[0.1, 0.5, 1, 2, 5],
)


def metrics_response() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
