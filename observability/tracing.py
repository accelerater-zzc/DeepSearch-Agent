"""LangSmith tracing helpers — thin wrappers so agents stay decoupled."""
from __future__ import annotations

import functools
import time
from typing import Any, Callable

from langsmith import Client as LangSmithClient
from langsmith import traceable

from config.settings import settings

_client: LangSmithClient | None = None


def get_client() -> LangSmithClient:
    global _client
    if _client is None:
        _client = LangSmithClient(api_key=settings.langsmith_api_key)
    return _client


def trace_agent(name: str):
    """Decorator: wraps an async function with a LangSmith run."""
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        @traceable(name=name, project_name=settings.langsmith_project)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await fn(*args, **kwargs)
        return wrapper
    return decorator
