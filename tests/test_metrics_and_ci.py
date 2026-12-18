"""
tests/test_metrics_and_ci.py
============================
Tests for Prometheus /metrics exposition endpoint and CI quality/Docker checks.
"""

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app


client = TestClient(app)


def _png_bytes(color=(100, 100, 100)):
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_metrics_endpoint_exposes_prometheus_format():
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_hm = np.zeros((64, 64), dtype=np.float32)
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    mock_out = {
        "is_valid": True,
        "analysis_id": "ANL-METRIC1",
        "timestamp": "2026-12-19T00:00:00Z",
        "status": "COMPLETED",
        "pipeline_version": "3.0.0 (Tri-Ensemble)",
        "provenance": {"convnext": "OK"},
        "tta_enabled": False,
        "colormap": "jet",
        "class_name": "Glioma Tumor",
        "confidence": 96.0,
        "uncertainty": 7.5,
        "is_tumor": True,
        "location": "Frontal Lobe",
        "tumor_percentage": 5.0,
        "severity": "Moderate",
        "severity_color": "#f59e0b",
        "inference_time": 0.3,
        "classes": ["No Tumor", "Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor"],
        "avg_pred": np.array([0.01, 0.96, 0.02, 0.01]),
        "pred_dict": {"ConvNeXtSmall": np.array([0.01, 0.96, 0.02, 0.01])},
        "gradcam_overlay": dummy_img,
        "gradcam_pp_overlay": dummy_img,
        "segmentation_img": dummy_img,
        "tumor_mask": dummy_mask,
        "heatmap_raw": dummy_hm,
        "heatmap_pp_raw": dummy_hm,
        "img": dummy_img,
    }

    png = _png_bytes((115, 115, 115))
    with patch("src.api.predict_tumor_logic", return_value=mock_out), \
         patch("src.api.log_scan"):
        client.get("/health")
        client.post("/api/v1/predict", files={"file": ("m1.png", png, "image/png")})
        client.post("/api/v1/predict", files={"file": ("m2.png", png, "image/png")})

    res = client.get("/metrics")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/plain")
    body = res.text
    assert "braintumorxai_http_requests_total" in body
    assert "braintumorxai_http_request_duration_seconds_bucket" in body
    assert 'braintumorxai_inference_requests_total{outcome="completed"} 1' in body
    assert 'braintumorxai_inference_requests_total{outcome="cache_hit"} 1' in body
    assert 'braintumorxai_inference_predictions_total{class_name="Glioma Tumor"} 2' in body
    assert "braintumorxai_cache_hits_total 1" in body


def test_ci_workflow_enforces_coverage_and_docker_smoke_test():
    ci_cfg = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = ci_cfg["jobs"]
    assert "quality-and-tests" in jobs
    assert "docker-smoke-test" in jobs

    pytest_steps = "\n".join(s.get("run", "") for s in jobs["quality-and-tests"]["steps"])
    assert "--cov-fail-under=80" in pytest_steps
