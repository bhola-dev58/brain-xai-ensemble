"""
tests/test_batch_triage.py
==========================
Tests for Task 2.2 — Batch MRI Upload & Triage Queue (Backend + UI Contract).
"""

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app, MAX_BATCH_FILES


client = TestClient(app)


def _make_png_bytes(color=(128, 128, 128)):
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_result(class_name, confidence, is_tumor, severity, analysis_id):
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_hm = np.zeros((64, 64), dtype=np.float32)
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    return {
        "is_valid": True,
        "analysis_id": analysis_id,
        "timestamp": "2026-12-19T00:00:00Z",
        "status": "COMPLETED",
        "pipeline_version": "3.0.0 (Tri-Ensemble)",
        "provenance": {"convnext": "OK"},
        "tta_enabled": False,
        "colormap": "jet",
        "class_name": class_name,
        "confidence": confidence,
        "uncertainty": 12.5,
        "is_tumor": is_tumor,
        "location": "Frontal Lobe",
        "tumor_percentage": 6.4 if is_tumor else 0.0,
        "severity": severity,
        "severity_color": "#ef4444" if severity == "High" else "#22c55e",
        "inference_time": 0.42,
        "classes": ["No Tumor", "Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor"],
        "avg_pred": np.array([0.05, 0.85, 0.05, 0.05]),
        "pred_dict": {"ConvNeXtSmall": np.array([0.05, 0.85, 0.05, 0.05])},
        "gradcam_overlay": dummy_img,
        "gradcam_pp_overlay": dummy_img,
        "segmentation_img": dummy_img,
        "tumor_mask": dummy_mask,
        "heatmap_raw": dummy_hm,
        "heatmap_pp_raw": dummy_hm,
        "img": dummy_img,
    }


class TestBatchPredictEndpoint:
    """Backend tests for POST /api/predict/batch."""

    def test_batch_triage_sorts_by_severity_and_confidence(self):
        mock_outputs = [
            _mock_result("No Tumor", 98.1, False, "Normal", "AID-CLEAR"),
            _mock_result("Meningioma Tumor", 84.0, True, "Moderate", "AID-MOD"),
            _mock_result("Glioma Tumor", 96.5, True, "High", "AID-HIGH"),
            _mock_result("Pituitary Tumor", 72.0, True, "Low", "AID-LOW"),
        ]

        with patch("src.api.predict_tumor_logic", side_effect=mock_outputs), \
             patch("src.api.log_scan"):
            res = client.post(
                "/api/predict/batch",
                files=[
                    ("files", ("clear.png", _make_png_bytes((100, 100, 100)), "image/png")),
                    ("files", ("moderate.png", _make_png_bytes((110, 110, 110)), "image/png")),
                    ("files", ("high.png", _make_png_bytes((120, 120, 120)), "image/png")),
                    ("files", ("low.png", _make_png_bytes((130, 130, 130)), "image/png")),
                ],
                data={"use_tta": "false", "colormap": "jet"},
            )

        assert res.status_code == 200
        body = res.json()
        assert body["total_files"] == 4
        assert body["completed_count"] == 4
        assert body["failed_count"] == 0
        assert body["high_priority_count"] == 2

        ordered_names = [item["filename"] for item in body["results"]]
        assert ordered_names == ["high.png", "moderate.png", "low.png", "clear.png"]
        assert "gradcam_overlay_b64" not in body["results"][0]

    def test_batch_isolates_invalid_file_without_failing_valid_ones(self):
        png = _make_png_bytes()
        valid_out = _mock_result("Glioma Tumor", 97.2, True, "High", "AID-VALID")

        with patch("src.api.predict_tumor_logic", return_value=valid_out), \
             patch("src.api.log_scan"):
            res = client.post(
                "/api/predict/batch",
                files=[
                    ("files", ("corrupt.png", b"not-an-image", "image/png")),
                    ("files", ("valid.png", png, "image/png")),
                ],
            )

        assert res.status_code == 200
        body = res.json()
        assert body["total_files"] == 2
        assert body["completed_count"] == 1
        assert body["failed_count"] == 1
        assert body["results"][0]["filename"] == "valid.png"
        assert body["results"][0]["status"] == "COMPLETED"
        assert body["results"][1]["filename"] == "corrupt.png"
        assert body["results"][1]["status"] == "FAILED"

    def test_batch_include_visuals_returns_overlays(self):
        png = _make_png_bytes()
        valid_out = _mock_result("Glioma Tumor", 95.8, True, "High", "AID-VIS")

        with patch("src.api.predict_tumor_logic", return_value=valid_out), \
             patch("src.api.log_scan"):
            res = client.post(
                "/api/predict/batch",
                files=[("files", ("scan.png", png, "image/png"))],
                data={"include_visuals": "true"},
            )

        assert res.status_code == 200
        item = res.json()["results"][0]
        assert "gradcam_overlay_b64" in item
        assert "tumor_mask_b64" in item

    def test_batch_rejects_exceeding_max_files(self):
        png = _make_png_bytes()
        too_many = [("files", (f"s_{i}.png", png, "image/png")) for i in range(MAX_BATCH_FILES + 1)]
        res = client.post("/api/predict/batch", files=too_many)
        assert res.status_code == 400
        assert "Batch limit exceeded" in res.json()["detail"]


class TestBatchUiContract:
    """Verifies multi-file input and triage queue DOM hooks exist cleanly."""

    def test_html_contains_batch_triage_elements(self):
        html = Path("static/index.html").read_text(encoding="utf-8")
        assert 'id="mri-file-input"' in html
        assert "multiple" in html
        assert 'id="triage-queue-list"' in html
        assert 'id="triage-progress-wrap"' in html
        assert 'id="btn-queue-samples"' in html
