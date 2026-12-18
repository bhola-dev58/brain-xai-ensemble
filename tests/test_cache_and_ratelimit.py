"""
tests/test_cache_and_ratelimit.py
=================================
Tests for O(1) SHA-256 InferenceLRUCache and deque-based SlidingWindowRateLimiter (429).
"""

import io
import time
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app
from src.cache import InferenceLRUCache
from src.security import SlidingWindowRateLimiter


client = TestClient(app)


def _png_bytes(color=(128, 128, 128)):
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_inference_result():
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_hm = np.zeros((64, 64), dtype=np.float32)
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    return {
        "is_valid": True,
        "analysis_id": "ANL-CACHE01",
        "timestamp": "2026-12-19T00:00:00Z",
        "status": "COMPLETED",
        "pipeline_version": "3.0.0 (Tri-Ensemble)",
        "provenance": {"convnext": "OK"},
        "tta_enabled": False,
        "colormap": "jet",
        "class_name": "Glioma Tumor",
        "confidence": 95.5,
        "uncertainty": 9.2,
        "is_tumor": True,
        "location": "Frontal Lobe",
        "tumor_percentage": 4.5,
        "severity": "Moderate",
        "severity_color": "#f59e0b",
        "inference_time": 0.35,
        "classes": ["No Tumor", "Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor"],
        "avg_pred": np.array([0.01, 0.955, 0.02, 0.015]),
        "pred_dict": {"ConvNeXtSmall": np.array([0.01, 0.955, 0.02, 0.015])},
        "gradcam_overlay": dummy_img,
        "gradcam_pp_overlay": dummy_img,
        "segmentation_img": dummy_img,
        "tumor_mask": dummy_mask,
        "heatmap_raw": dummy_hm,
        "heatmap_pp_raw": dummy_hm,
        "img": dummy_img,
    }


class TestInferenceLRUCache:
    def test_lru_eviction_and_recency_promotion(self):
        cache = InferenceLRUCache(max_items=2, ttl_seconds=60.0)
        cache.put(("k1",), {"val": 1})
        cache.put(("k2",), {"val": 2})
        # Access k1 so k2 becomes least-recently-used
        assert cache.get(("k1",)) == {"val": 1}
        cache.put(("k3",), {"val": 3})

        assert cache.get(("k2",)) is None
        assert cache.get(("k1",)) == {"val": 1}
        assert cache.get(("k3",)) == {"val": 3}

    def test_ttl_expiration(self):
        cache = InferenceLRUCache(max_items=4, ttl_seconds=1.0)
        with patch("src.cache.time.monotonic", side_effect=[100.0, 102.0]):
            cache.put(("k1",), {"val": 1})
            assert cache.get(("k1",)) is None

    def test_predict_endpoint_uses_sha256_cache(self):
        png = _png_bytes((120, 120, 120))
        with patch("src.api.predict_tumor_logic", return_value=_mock_inference_result()) as mock_fn, \
             patch("src.api.log_scan"):
            res1 = client.post("/api/v1/predict", files={"file": ("a.png", png, "image/png")})
            res2 = client.post("/api/v1/predict", files={"file": ("b.png", png, "image/png")})
            res3 = client.post(
                "/api/v1/predict",
                files={"file": ("c.png", png, "image/png")},
                data={"colormap": "turbo"},
            )

        assert res1.status_code == 200
        assert res2.status_code == 200
        assert res3.status_code == 200
        assert res1.json()["cache_hit"] is False
        assert res2.json()["cache_hit"] is True
        assert res2.json()["filename"] == "b.png"
        assert res3.json()["cache_hit"] is False
        assert mock_fn.call_count == 2


class TestSlidingWindowRateLimiter:
    def test_sliding_window_allows_and_blocks(self):
        limiter = SlidingWindowRateLimiter()
        with patch("src.security.time.monotonic", side_effect=[10.0, 10.1, 10.2, 16.0]):
            assert limiter.allow("ip:1", 2, 5.0)[0] is True
            assert limiter.allow("ip:1", 2, 5.0)[0] is True
            allowed, remaining, retry_after = limiter.allow("ip:1", 2, 5.0)
            assert allowed is False
            assert remaining == 0
            assert retry_after >= 1
            # After window slides past 15.0s, requests are allowed again
            assert limiter.allow("ip:1", 2, 5.0)[0] is True

    def test_predict_returns_429_when_rate_limit_exceeded(self, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
        monkeypatch.setenv("RATE_LIMIT_REQUESTS", "2")
        monkeypatch.setenv("RATE_LIMIT_WINDOW_SEC", "60")

        with patch("src.api.predict_tumor_logic", return_value=_mock_inference_result()), \
             patch("src.api.log_scan"):
            r1 = client.post("/api/v1/predict", files={"file": ("1.png", _png_bytes((50, 50, 50)), "image/png")})
            r2 = client.post("/api/v1/predict", files={"file": ("2.png", _png_bytes((60, 60, 60)), "image/png")})
            r3 = client.post("/api/v1/predict", files={"file": ("3.png", _png_bytes((70, 70, 70)), "image/png")})

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert r3.headers["X-RateLimit-Limit"] == "2"
        assert "Rate limit exceeded" in r3.json()["detail"]
