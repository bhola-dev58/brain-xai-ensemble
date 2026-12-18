"""Shared pytest fixtures ensuring test isolation across caches and limiters."""

import pytest

from src.cache import inference_cache
from src.security import rate_limiter


@pytest.fixture(autouse=True)
def _reset_runtime_state():
    inference_cache.clear()
    rate_limiter.reset()
    yield
    inference_cache.clear()
    rate_limiter.reset()
