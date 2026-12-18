"""
src/cache.py
============
Thread-safe O(1) Content-Addressable LRU Cache for MRI inference payloads.

Uses collections.OrderedDict to achieve O(1) lookup, O(1) recency promotion,
and O(1) oldest-entry eviction under a fixed memory cap.
"""

import copy
import hashlib
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple


class InferenceLRUCache:
    """Bounded thread-safe LRU cache with TTL expiration."""

    def __init__(self, max_items: int = 64, ttl_seconds: float = 3600.0) -> None:
        self.max_items = max(1, int(max_items))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._store: OrderedDict[Tuple[Any, ...], Tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: Tuple[Any, ...]) -> Optional[dict]:
        """Retrieves cached payload in O(1) time if present and unexpired."""
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            created_at, payload = entry
            if (now - created_at) > self.ttl_seconds:
                del self._store[key]
                self._misses += 1
                return None

            self._store.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(payload)

    def put(self, key: Tuple[Any, ...], payload: dict) -> None:
        """Inserts or updates a payload in O(1) time, evicting LRU if full."""
        now = time.monotonic()
        snapshot = copy.deepcopy(payload)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now, snapshot)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Clears all cached entries and resets hit/miss telemetry."""
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict:
        """Returns O(1) cache telemetry snapshot."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total * 100.0) if total > 0 else 0.0
            return {
                "size": len(self._store),
                "max_items": self.max_items,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": round(hit_rate, 2),
            }


def is_cache_enabled() -> bool:
    return os.getenv("INFERENCE_CACHE_ENABLED", "true").lower() in ("1", "true", "yes")


def make_cache_key(
    raw_bytes: bytes,
    use_tta: bool,
    colormap: str,
    include_visuals: bool,
) -> Tuple[str, bool, str, bool]:
    """Computes SHA-256 content-addressable cache key."""
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return (digest, bool(use_tta), str(colormap or "jet").strip().lower(), bool(include_visuals))


inference_cache = InferenceLRUCache(
    max_items=int(os.getenv("INFERENCE_CACHE_MAX_ITEMS", "64")),
    ttl_seconds=float(os.getenv("INFERENCE_CACHE_TTL_SEC", "3600")),
)
