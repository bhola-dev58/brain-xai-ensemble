"""
tests/test_ood_and_calibration.py
================================
Tests for Non-MRI Out-of-Distribution (OOD) Guard and Softmax Temperature Scaling.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import src.inference as inference_mod
from src.api import app
from src.inference import calibrate_probabilities, compute_ece, predict_tumor_logic
from src.processor import validate_mri_ood


client = TestClient(app)


def _color_photo_png_bytes():
    # High chromatic saturation synthetic color image (red/blue/green blocks)
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :32] = [255, 20, 20]
    arr[:, 32:] = [20, 40, 245]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class TestOODGuard:
    def test_accepts_real_sample_mri_scans(self):
        sample = Path("static/samples/sample_glioma.jpg")
        if not sample.exists():
            pytest.skip("Sample MRI not available")
        rgb = cv2.cvtColor(cv2.imread(str(sample)), cv2.COLOR_BGR2RGB)
        ok, reason, metrics = validate_mri_ood(rgb, check_uniform=True)
        assert ok is True
        assert reason == "OK"
        assert metrics["mean_channel_spread"] < 5.0

    def test_rejects_high_saturation_color_photo(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:, :] = [240, 30, 30]
        ok, reason, metrics = validate_mri_ood(arr)
        assert ok is False
        assert "non-MRI" in reason
        assert metrics["mean_channel_spread"] > 18.0

    def test_rejects_uniform_blank_frame_when_enabled(self):
        blank = np.full((64, 64, 3), 128, dtype=np.uint8)
        ok, reason, metrics = validate_mri_ood(blank, check_uniform=True)
        assert ok is False
        assert "uniform or blank" in reason
        assert metrics["intensity_entropy"] == 0.0

    def test_api_rejects_color_non_mri_with_422_and_records_metric(self):
        res = client.post(
            "/api/v1/predict",
            files={"file": ("vacation.png", _color_photo_png_bytes(), "image/png")},
        )
        assert res.status_code == 422
        assert "non-MRI" in res.json()["detail"]

        metrics_text = client.get("/metrics").text
        assert 'braintumorxai_inference_requests_total{outcome="ood_rejected"} 1' in metrics_text


class TestTemperatureCalibration:
    def test_temperature_identity_and_smoothing(self):
        p = np.array([0.02, 0.94, 0.02, 0.02], dtype=np.float32)
        p_id = calibrate_probabilities(p, temperature=1.0)
        np.testing.assert_allclose(p_id, p, atol=1e-5)

        p_soft = calibrate_probabilities(p, temperature=2.0)
        assert np.isclose(np.sum(p_soft), 1.0, atol=1e-5)
        assert np.argmax(p_soft) == 1
        assert p_soft[1] < p[1]

    def test_invalid_temperature_raises(self):
        with pytest.raises(ValueError):
            calibrate_probabilities(np.array([0.5, 0.5]), temperature=0.0)

    def test_compute_ece(self):
        probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.8, 0.2], [0.2, 0.8]])
        labels = np.array([0, 0, 0, 1])
        ece = compute_ece(probs, labels, n_bins=5)
        assert 0.0 <= ece < 0.2

    def test_predict_tumor_logic_applies_env_temperature(self, monkeypatch):
        mock_224 = MagicMock()
        mock_224.predict.return_value = np.array([[0.02, 0.94, 0.02, 0.02]], dtype=np.float32)
        mock_299 = MagicMock()
        mock_299.predict.return_value = np.array([[0.02, 0.94, 0.02, 0.02]], dtype=np.float32)

        monkeypatch.setenv("ENSEMBLE_TEMPERATURE", "1.5")
        img = np.full((128, 128, 3), 140, dtype=np.uint8)

        with patch.object(inference_mod, "model_convnext", mock_224), \
             patch.object(inference_mod, "model_inc", mock_299), \
             patch.object(inference_mod, "model_dense", mock_224), \
             patch.object(inference_mod, "_grad_model_dense", None), \
             patch.object(inference_mod, "_grad_model_convnext", None):
            res = predict_tumor_logic(img)

        assert res["is_valid"] is True
        assert res["calibrated"] is True
        assert res["temperature"] == 1.5
        assert "Temperature-Calibrated" in res["confidence_metric"]
        assert res["confidence"] < 94.0
