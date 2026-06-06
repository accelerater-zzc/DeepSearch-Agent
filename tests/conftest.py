import pytest

# make all async tests work without per-test decorator
pytest_plugins = ["pytest_asyncio"]
