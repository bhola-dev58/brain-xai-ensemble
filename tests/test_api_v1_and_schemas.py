"""
tests/test_api_v1_and_schemas.py
================================
Tests for versioned /api/v1 routes, typed Pydantic OpenAPI schemas, and non-blocking execution.
"""

import io
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app


client = TestClient(app)


def _png_bytes():
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_api_v1_health_and_models_backward_compatible():
    res_legacy = client.get("/api/health")
    res_v1 = client.get("/api/v1/health")
    assert res_legacy.status_code == 200
    assert res_v1.status_code == 200
    assert res_legacy.json() == res_v1.json()

    mod_legacy = client.get("/api/models")
    mod_v1 = client.get("/api/v1/models")
    assert mod_legacy.status_code == 200
    assert mod_v1.status_code == 200
    assert mod_legacy.json() == mod_v1.json()


def test_openapi_schema_exposes_typed_response_models():
    schema = app.openapi()
    components = schema.get("components", {}).get("schemas", {})
    assert "PredictResponse" in components
    assert "BatchPredictResponse" in components
    assert "HealthResponse" in components
    assert "/api/v1/predict" in schema["paths"]
    assert "/api/predict" in schema["paths"]


def test_v1_predict_returns_typed_payload():
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_hm = np.zeros((64, 64), dtype=np.float32)
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    mock_out = {
        "is_valid": True,
        "analysis_id": "ANL-V1TEST",
        "timestamp": "2026-12-19T00:00:00Z",
        "status": "COMPLETED",
        "pipeline_version": "3.0.0 (Tri-Ensemble)",
        "provenance": {"convnext": "OK"},
        "tta_enabled": False,
        "colormap": "jet",
        "class_name": "No Tumor",
        "confidence": 96.4,
        "uncertainty": 8.1,
        "is_tumor": False,
        "location": "N/A",
        "tumor_percentage": 0.0,
        "severity": "Normal",
        "severity_color": "#22c55e",
        "inference_time": 0.25,
        "classes": ["No Tumor", "Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor"],
        "avg_pred": np.array([0.964, 0.012, 0.012, 0.012]),
        "pred_dict": {"ConvNeXtSmall": np.array([0.964, 0.012, 0.012, 0.012])},
        "gradcam_overlay": dummy_img,
        "gradcam_pp_overlay": dummy_img,
        "segmentation_img": dummy_img,
        "tumor_mask": dummy_mask,
        "heatmap_raw": dummy_hm,
        "heatmap_pp_raw": dummy_hm,
        "img": dummy_img,
    }

    with patch("src.api.predict_tumor_logic", return_value=mock_out), \
         patch("src.api.log_scan"):
        res = client.post(
            "/api/v1/predict",
            files={"file": ("scan.png", _png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["analysis_id"] == "ANL-V1TEST"
    assert body["class_name"] == "No Tumor"
    assert body["cache_hit"] is False
    assert body["calibrated"] is False
