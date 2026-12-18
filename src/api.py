"""
FastAPI REST backend for BrainTumorXAI.

Endpoints:
    GET  /api/health               — Liveness and model readiness probe (public).
    GET  /api/models               — Architecture telemetry and ensemble weights (public).
    POST /api/predict              — Brain MRI classification with Grad-CAM and Grad-CAM++ overlays (protected).
    POST /api/predict/batch        — Batch MRI upload & severity-sorted triage processing (protected).
    POST /api/report               — Generates downloadable clinical PDF diagnostic report (protected).
    GET  /api/reports/{analysis_id} — Securely retrieves a previously generated report by analysis ID (protected).
    GET  /api/history              — Securely retrieves paginated patient case history records (protected).

Usage:
    python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""
import asyncio
import base64
import io
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile, Depends, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, PlainTextResponse
from PIL import Image

from src.cache import inference_cache, is_cache_enabled, make_cache_key
from src.metrics import metrics_registry
from src.processor import validate_mri_ood
from src.schemas import (
    BatchPredictResponse,
    HealthResponse,
    HistoryResponse,
    ModelsTelemetryResponse,
    PredictResponse,
    ProvenanceResponse,
    RootHealthResponse,
)

from src.config import (
    CONVNEXT_VOTE_WEIGHT,
    INCEPTION_VOTE_WEIGHT,
    DENSENET_VOTE_WEIGHT,
    CLASSES,
    REPORTS_DIR,
    HOST,
    PORT,
    logger
)
from src.logger import request_id_ctx
from src.inference import (
    predict_tumor_logic,
    is_ensemble_ready,
    get_model_status,
    init_models,
)
from src.report_generator import generate_pdf_report
from src.database import (
    log_scan,
    get_scan_by_analysis_id,
    get_scan_provenance,
    get_scans_paginated,
    get_scan_count,
)
from src.security import (
    validate_and_read_upload,
    validate_image_content,
    validate_image_dimensions,
    sanitize_filename,
    sanitize_patient_metadata,
    validate_analysis_id,
    require_api_key,
    require_rate_limit,
)

# ------------------------------------------------------------------ #
# Application Factory, Lifespan, and Settings
# ------------------------------------------------------------------ #
ENABLE_DOCS = os.getenv("ENABLE_API_DOCS", "true").lower() in ("true", "1", "yes")
ENABLE_KEEP_ALIVE = os.getenv("ENABLE_KEEP_ALIVE", "false").lower() in ("true", "1", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application startup and shutdown lifecycle events with
    operational diagnostic logging and optional keep-alive monitor task.
    """
    ready = is_ensemble_ready()
    status_map = get_model_status()
    active_count = sum(status_map.values())
    logger.info(
        f"BrainTumorXAI API starting up. Host={HOST}, Port={PORT}, "
        f"Ensemble ready={ready} ({active_count}/3 models active: {status_map})"
    )

    init_task = None
    if not ready:
        async def _background_init():
            await asyncio.sleep(0.5)
            try:
                await asyncio.to_thread(init_models)
            except Exception as init_err:
                logger.warning(f"Background model initialization note: {init_err}")

        init_task = asyncio.create_task(_background_init())

    monitor_instance = None
    monitor_task = None
    if ENABLE_KEEP_ALIVE:
        try:
            from src.monitor import HealthMonitor
            monitor_instance = HealthMonitor()
            monitor_task = asyncio.create_task(monitor_instance.async_run_loop())
            logger.info("Embedded keep-alive health monitor background task started.")
        except Exception as mon_err:
            logger.warning(f"Could not start embedded keep-alive monitor: {mon_err}")

    yield

    if monitor_task is not None and monitor_instance is not None:
        try:
            monitor_instance.stop()
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)
            logger.info("Embedded keep-alive health monitor background task stopped.")
        except Exception as stop_err:
            logger.warning(f"Error stopping embedded keep-alive monitor: {stop_err}")

    logger.info("BrainTumorXAI API shutting down cleanly.")


app = FastAPI(
    title="BrainTumorXAI Clinical AI API",
    description=(
        "REST API for the Explainable Brain Tumor Diagnostic System. "
        "Provides Tri-Ensemble (ConvNeXtSmall + InceptionV3 + DenseNet121) classification, "
        "Grad-CAM / Grad-CAM++ explainability, uncertainty estimation, and PDF report generation."
    ),
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# Versioned API router mounted under both /api (backward compatible) and /api/v1
api_router = APIRouter()

# ------------------------------------------------------------------ #
# Request Observability & Tracing Middleware
# ------------------------------------------------------------------ #
@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """
    Tracks request lifecycle, assigns and propagates X-Request-ID,
    measures request processing duration, and securely logs status codes.
    Excludes query parameters, body contents, and patient PHI from logs.
    """
    # 1. Extract or generate unique request ID
    req_id = request.headers.get("X-Request-ID")
    if not req_id or not re.match(r"^[a-zA-Z0-9_\-]{8,64}$", req_id):
        req_id = str(uuid.uuid4())

    token = request_id_ctx.set(req_id)
    start_time = time.perf_counter()

    # Route and method (query strings explicitly excluded for privacy)
    method = request.method
    path = request.url.path

    try:
        response: Response = await call_next(request)
        elapsed_s = time.perf_counter() - start_time
        elapsed_ms = elapsed_s * 1000.0
        response.headers["X-Request-ID"] = req_id
        metrics_registry.record_http(method, path, response.status_code, elapsed_s)
        logger.info(
            f"{method} {path} status={response.status_code} duration={elapsed_ms:.2f}ms"
        )
        return response
    except Exception as unhandled_err:
        elapsed_s = time.perf_counter() - start_time
        elapsed_ms = elapsed_s * 1000.0
        metrics_registry.record_http(method, path, 500, elapsed_s)
        logger.error(
            f"{method} {path} status=500 duration={elapsed_ms:.2f}ms error={unhandled_err}",
            exc_info=True
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred while processing the request.",
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id},
        )
    finally:
        request_id_ctx.reset(token)


# Configurable CORS Settings
_cors_env = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
if _cors_env:
    if _cors_env == "*":
        allowed_origins = ["*"]
    else:
        allowed_origins = [orig.strip() for orig in _cors_env.split(",") if orig.strip()]
else:
    allowed_origins = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def _ndarray_to_base64(img: np.ndarray) -> str:
    """Encodes a numpy image array to a base64 PNG string for JSON transport."""
    pil_img = Image.fromarray(img.astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _decode_validated_image(contents: bytes, detected_format: str) -> np.ndarray:
    """Decodes validated image/DICOM bytes into a bounded (H, W, 3) uint8 RGB array."""
    if detected_format == "DICOM":
        try:
            import pydicom
            from src.dicom_reader import dicom_to_rgb
            ds = pydicom.dcmread(io.BytesIO(contents), force=True)
            rgb_img = dicom_to_rgb(ds)
        except ValueError as val_err:
            logger.warning(f"DICOM validation failure: {val_err}")
            raise HTTPException(
                status_code=422,
                detail=f"Could not decode DICOM: {val_err}",
            )
        except Exception as dicom_err:
            logger.warning(f"DICOM decode error: {dicom_err}")
            raise HTTPException(
                status_code=422,
                detail="Could not decode the uploaded DICOM file as a valid medical scan.",
            )
        img = rgb_img
    else:
        np_arr = np.frombuffer(contents, np.uint8)
        bgr_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            raise HTTPException(
                status_code=422,
                detail="Could not decode the uploaded file as a valid image. "
                       "Please upload a valid JPEG, PNG, or DICOM MRI scan.",
            )
        img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    if not np.all(np.isfinite(img)):
        raise HTTPException(
            status_code=422,
            detail="Uploaded image contains non-finite (NaN or Inf) pixel values.",
        )

    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.concatenate([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim != 3 or img.shape[2] != 3:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported image channel count: {img.shape}. Expected 2D or 3-channel RGB image.",
        )

    validate_image_dimensions(height=img.shape[0], width=img.shape[1])
    return img


async def _read_upload_as_numpy(file: UploadFile) -> np.ndarray:
    """
    Safely reads and decodes an uploaded medical scan file.
    Enforces maximum size bounds, magic byte checks, format validation,
    and dimension limits to prevent DoS and memory exhaustion.
    """
    contents = await validate_and_read_upload(file)
    detected_format = validate_image_content(contents)
    return _decode_validated_image(contents, detected_format)


# ------------------------------------------------------------------ #
# Public Endpoints (Liveness and Telemetry)
# ------------------------------------------------------------------ #
@app.get(
    "/metrics",
    summary="Prometheus Metrics Endpoint",
    description="Exposes HTTP latency histograms, inference counts, cache hits/misses, and 429 rejections in Prometheus format.",
    tags=["System"],
)
def prometheus_metrics() -> PlainTextResponse:
    """Prometheus 0.0.4 metrics exposition endpoint."""
    return PlainTextResponse(
        content=metrics_registry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get(
    "/health",
    response_model=RootHealthResponse,
    summary="Lightweight Process Liveness & Readiness Probe",
    description="Returns HTTP 200 process liveness with ready flag without invoking ML inference (Public).",
    tags=["System"],
)
def root_health_check() -> dict:
    """
    Lightweight health check for container probes and keep-alive monitors.
    Returns HTTP 200 immediately without executing any ML inference or model reloads.
    """
    ready = is_ensemble_ready()
    return {
        "status": "healthy" if ready else "degraded",
        "service": "BrainTumorXAI",
        "liveness": True,
        "ready": ready,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@api_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns server status and active ensemble status (Public).",
    tags=["System"],
)
def health_check() -> dict:
    """Liveness and model readiness endpoint."""
    ready = is_ensemble_ready()
    status_map = get_model_status()
    return {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "models_active": status_map,
        "pipeline_version": "3.0.0 (Tri-Ensemble)",
    }


@api_router.get(
    "/models",
    response_model=ModelsTelemetryResponse,
    summary="Model Ensemble Telemetry",
    description="Returns active model architectures and dynamic ensemble voting weights (Public).",
    tags=["System"],
)
def get_models_info() -> dict:
    """Telemetry endpoint."""
    return {
        "architecture": "Tri-Ensemble Deep Convolutional Framework",
        "classes": CLASSES,
        "weights": {
            "ConvNeXtSmall": CONVNEXT_VOTE_WEIGHT,
            "InceptionV3": INCEPTION_VOTE_WEIGHT,
            "DenseNet121": DENSENET_VOTE_WEIGHT,
        },
        "explainable_ai": ["Grad-CAM", "Grad-CAM++", "Morphological Contour Sizing"],
    }


MAX_BATCH_FILES = 20
_TRIAGE_SEVERITY_RANK = {
    "High": 0,
    "Moderate": 1,
    "Low": 2,
    "Uncertain": 3,
    "Normal": 4,
    "Clear": 4,
    "N/A": 5,
}


def _get_triage_sort_key(item: dict) -> tuple:
    """Sort key placing highest clinical severity & tumor confidence first."""
    if item.get("status") == "FAILED":
        return (6, 0.0)
    if not item.get("is_tumor", False):
        return (4, -float(item.get("confidence", 0.0)))
    sev_rank = _TRIAGE_SEVERITY_RANK.get(item.get("severity", "Uncertain"), 3)
    return (sev_rank, -float(item.get("confidence", 0.0)))


def _serialize_prediction_payload(
    result: dict,
    colormap: str,
    include_visuals: bool = True,
) -> dict:
    """Serializes predict_tumor_logic output into the canonical API JSON payload."""
    pred_breakdown = {
        cls: round(float(prob) * 100, 4)
        for cls, prob in zip(result["classes"], result["avg_pred"])
    }
    individual_probs = {
        m_name: {
            cls: round(float(p) * 100, 4) for cls, p in zip(result["classes"], probs)
        }
        for m_name, probs in result.get("pred_dict", {}).items()
    }

    payload = {
        "analysis_id": result.get("analysis_id"),
        "timestamp": result.get("timestamp"),
        "status": result.get("status", "COMPLETED"),
        "pipeline_version": result.get("pipeline_version"),
        "provenance": result.get("provenance"),
        "tta_enabled": result.get("tta_enabled", False),
        "colormap": result.get("colormap", colormap),
        "class_name": result["class_name"],
        "confidence": round(result["confidence"], 2),
        "confidence_metric": result.get("confidence_metric", "Ensemble Softmax Probability (Uncalibrated)"),
        "calibrated": bool(result.get("calibrated", False)),
        "temperature": float(result.get("temperature", 1.0)),
        "uncertainty_entropy": round(result.get("uncertainty", 0.0), 2),
        "uncertainty_metric": result.get("uncertainty_metric", "Normalized Shannon Entropy of Softmax Distribution"),
        "is_tumor": result["is_tumor"],
        "location": result["location"],
        "tumor_percentage": round(result["tumor_percentage"], 2),
        "severity": result["severity"],
        "severity_color": result["severity_color"],
        "inference_time_seconds": round(result["inference_time"], 4),
        "prediction_breakdown": pred_breakdown,
        "individual_model_breakdown": individual_probs,
    }

    if include_visuals:
        hm_raw = result.get("heatmap_raw")
        hm_pp_raw = result.get("heatmap_pp_raw")
        tumor_mask = result.get("tumor_mask")
        cropped = result.get("img")
        payload.update({
            "gradcam_overlay_b64": _ndarray_to_base64(result["gradcam_overlay"]),
            "gradcam_pp_overlay_b64": _ndarray_to_base64(result["gradcam_pp_overlay"]),
            "segmentation_b64": _ndarray_to_base64(result["segmentation_img"]),
            "tumor_mask_b64": _ndarray_to_base64(tumor_mask) if tumor_mask is not None else None,
            "heatmap_raw_b64": _ndarray_to_base64(np.uint8(np.clip(hm_raw, 0, 1) * 255)) if hm_raw is not None else None,
            "heatmap_pp_raw_b64": _ndarray_to_base64(np.uint8(np.clip(hm_pp_raw, 0, 1) * 255)) if hm_pp_raw is not None else None,
            "img_cropped_b64": _ndarray_to_base64(cropped) if cropped is not None else None,
        })

    return payload


async def _execute_scan_pipeline(
    file: UploadFile,
    use_tta: bool,
    colormap: str,
    include_visuals: bool = True,
) -> dict:
    """Validates, checks SHA-256 LRU cache, infers, logs, and serializes one MRI scan."""
    t0 = time.perf_counter()
    safe_name = sanitize_filename(file.filename)
    logger.info(f"Processing prediction request: tta_enabled={use_tta} colormap={colormap}")

    contents = await validate_and_read_upload(file)
    detected_format = validate_image_content(contents)

    cache_key = None
    if is_cache_enabled():
        cache_key = make_cache_key(contents, use_tta=use_tta, colormap=colormap, include_visuals=include_visuals)
        cached = inference_cache.get(cache_key)
        if cached is not None:
            cached["cache_hit"] = True
            cached["filename"] = safe_name
            cached["inference_time_seconds"] = round(time.perf_counter() - t0, 4)
            metrics_registry.record_inference_outcome("cache_hit", cached.get("class_name", ""))
            return cached

    img = _decode_validated_image(contents, detected_format)

    if os.getenv("OOD_GUARD_ENABLED", "true").lower() in ("1", "true", "yes"):
        is_mri, ood_reason, ood_metrics = validate_mri_ood(img)
        if not is_mri:
            logger.warning(f"OOD non-MRI upload rejected ({safe_name}): {ood_metrics}")
            metrics_registry.record_inference_outcome("ood_rejected")
            raise HTTPException(status_code=422, detail=ood_reason)

    # Offload CPU-bound Tri-Ensemble & Grad-CAM inference so the async event loop stays responsive
    result = await asyncio.to_thread(predict_tumor_logic, img, use_tta=use_tta, colormap=colormap)

    if not result.get("is_valid"):
        code = result.get("code", "UNKNOWN_ERROR")
        try:
            log_scan(
                predicted_class="FAILED",
                confidence_pct=0.0,
                is_tumor=False,
                severity="N/A",
                tumor_area_pct=0.0,
                location="N/A",
                inference_time=0.0,
                scan_filename=safe_name,
                input_type="IMAGE",
                analysis_id=result.get("analysis_id"),
                timestamp=result.get("timestamp"),
                status="FAILED",
                error_code=code,
                pipeline_version=result.get("pipeline_version"),
            )
        except Exception as db_err:
            logger.warning(f"Could not record failed scan in database: {db_err}")

        status_code = 503 if code == "MODELS_UNAVAILABLE" else 400
        metrics_registry.record_inference_outcome("failed")
        raise HTTPException(status_code=status_code, detail=result.get("error", "Inference failed."))

    try:
        log_scan(
            predicted_class=result["class_name"],
            confidence_pct=result["confidence"],
            is_tumor=result["is_tumor"],
            severity=result["severity"],
            tumor_area_pct=result["tumor_percentage"],
            location=result["location"],
            inference_time=result["inference_time"],
            scan_filename=safe_name,
            input_type="IMAGE",
            analysis_id=result.get("analysis_id"),
            timestamp=result.get("timestamp"),
            status=result.get("status", "COMPLETED"),
            pipeline_version=result.get("pipeline_version"),
            model_provenance=result.get("provenance"),
        )
    except Exception as log_err:
        logger.warning(f"Could not log scan to database: {log_err}")

    payload = _serialize_prediction_payload(result, colormap=colormap, include_visuals=include_visuals)
    payload["filename"] = safe_name
    payload["cache_hit"] = False
    metrics_registry.record_inference_outcome("completed", result.get("class_name", ""))
    if cache_key is not None:
        inference_cache.put(cache_key, payload)
    return payload


# ------------------------------------------------------------------ #
# Protected Endpoints (Inference, Reporting, and History)
# ------------------------------------------------------------------ #
@api_router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict brain tumor from MRI",
    description=(
        "Upload a brain MRI image (JPEG/PNG/DICOM). "
        "Returns classification result, confidence score, uncertainty entropy, "
        "individual model votes, and base64-encoded Grad-CAM and Grad-CAM++ overlays."
    ),
    tags=["Inference"],
)
async def predict(
    file: UploadFile = File(..., description="Brain MRI image file (JPEG, PNG, or DICOM)"),
    use_tta: bool = Form(False, description="Enable 5-pass Test-Time Augmentation (TTA)"),
    colormap: str = Form("jet", description="Colormap for XAI saliency overlay (jet, turbo, inferno, viridis)"),
    _auth: Optional[str] = Depends(require_api_key),
    _rate: None = Depends(require_rate_limit),
) -> dict:
    """Performs full Tri-Ensemble inference with multi-modal XAI overlays."""
    return await _execute_scan_pipeline(file, use_tta=use_tta, colormap=colormap, include_visuals=True)


@api_router.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    summary="Batch predict and triage multiple MRI scans",
    description=(
        f"Upload up to {MAX_BATCH_FILES} brain MRI images (JPEG/PNG/DICOM). "
        "Returns triage-sorted diagnostic results with per-file error isolation."
    ),
    tags=["Inference"],
)
async def predict_batch(
    files: List[UploadFile] = File(..., description="List of brain MRI image files"),
    use_tta: bool = Form(False, description="Enable 5-pass Test-Time Augmentation (TTA)"),
    colormap: str = Form("jet", description="Colormap for XAI saliency overlay (jet, turbo, inferno, viridis)"),
    include_visuals: bool = Form(False, description="Include base64 XAI overlays for each scan"),
    _auth: Optional[str] = Depends(require_api_key),
    _rate: None = Depends(require_rate_limit),
) -> dict:
    """Processes a batch of MRI scans and returns them ranked by clinical triage priority."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one MRI scan file is required.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Batch limit exceeded: maximum {MAX_BATCH_FILES} files per request.",
        )

    batch_results = []
    completed_count = 0
    failed_count = 0
    high_priority_count = 0

    for idx, upload_file in enumerate(files):
        safe_name = sanitize_filename(upload_file.filename)
        try:
            item = await _execute_scan_pipeline(
                upload_file,
                use_tta=use_tta,
                colormap=colormap,
                include_visuals=include_visuals,
            )
            item["queue_index"] = idx
            completed_count += 1
            if item.get("is_tumor") and item.get("severity") in ("High", "Moderate"):
                high_priority_count += 1
            batch_results.append(item)
        except HTTPException as http_err:
            failed_count += 1
            batch_results.append({
                "queue_index": idx,
                "filename": safe_name,
                "status": "FAILED",
                "status_code": http_err.status_code,
                "error": str(http_err.detail),
                "is_tumor": False,
                "confidence": 0.0,
                "severity": "N/A",
            })
        except Exception as err:
            logger.error(f"Unexpected batch item failure for {safe_name}: {err}")
            failed_count += 1
            batch_results.append({
                "queue_index": idx,
                "filename": safe_name,
                "status": "FAILED",
                "status_code": 500,
                "error": "Internal processing error.",
                "is_tumor": False,
                "confidence": 0.0,
                "severity": "N/A",
            })

    batch_results.sort(key=_get_triage_sort_key)

    return {
        "batch_id": f"BATCH-{uuid.uuid4().hex[:10].upper()}",
        "total_files": len(files),
        "completed_count": completed_count,
        "failed_count": failed_count,
        "high_priority_count": high_priority_count,
        "results": batch_results,
    }


@api_router.post(
    "/report",
    summary="Generate Clinical PDF Diagnostic Report",
    description="Upload an MRI image with patient details and receive a structured decision-support PDF report.",
    tags=["Reports"],
)
async def generate_report(
    file: UploadFile = File(..., description="Brain MRI image file (JPEG, PNG, or DICOM)"),
    patient_id: str = Form("PT-8942"),
    patient_name: str = Form("Anonymous Patient"),
    patient_age: str = Form("45"),
    patient_gender: str = Form("Unspecified"),
    analysis_id: Optional[str] = Form(None),
    _auth: Optional[str] = Depends(require_api_key),
    _rate: None = Depends(require_rate_limit),
):
    """Generates and streams a structured decision-support PDF report."""
    # Sanitize inputs
    safe_pid, safe_pname, safe_page, safe_pgender = sanitize_patient_metadata(
        patient_id, patient_name, patient_age, patient_gender
    )
    safe_aid = validate_analysis_id(analysis_id)
    safe_scan_name = sanitize_filename(file.filename)

    logger.info(f"Processing report generation request: analysis_id={safe_aid or 'pending'}")

    img = await _read_upload_as_numpy(file)
    diag_result = await asyncio.to_thread(predict_tumor_logic, img, analysis_id=safe_aid)

    if not diag_result.get("is_valid"):
        code = diag_result.get("code")
        status_code = 503 if code == "MODELS_UNAVAILABLE" else 400
        raise HTTPException(
            status_code=status_code,
            detail=diag_result.get("error", "Failed to process image for report.")
        )

    try:
        pdf_path = await asyncio.to_thread(
            generate_pdf_report,
            diag_result=diag_result,
            patient_id=safe_pid,
            patient_name=safe_pname,
            patient_age=safe_page,
            patient_gender=safe_pgender,
            analysis_id=diag_result.get("analysis_id"),
        )
    except ValueError as ve:
        logger.warning(f"Validation failure in report generation: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Internal report generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Report generation failed: an internal error occurred during report processing."
        )

    if not os.path.exists(pdf_path):
        raise HTTPException(
            status_code=500,
            detail="Report generation failed: output file not found."
        )

    # Record report path in audit database
    try:
        log_scan(
            predicted_class=diag_result["class_name"],
            confidence_pct=diag_result["confidence"],
            is_tumor=diag_result["is_tumor"],
            severity=diag_result["severity"],
            tumor_area_pct=diag_result["tumor_percentage"],
            location=diag_result["location"],
            inference_time=diag_result["inference_time"],
            patient_id=safe_pid,
            patient_name=safe_pname,
            patient_age=safe_page,
            patient_gender=safe_pgender,
            scan_filename=safe_scan_name,
            input_type="IMAGE",
            pdf_path=pdf_path,
            analysis_id=diag_result.get("analysis_id"),
            timestamp=diag_result.get("timestamp"),
            status=diag_result.get("status", "COMPLETED"),
            pipeline_version=diag_result.get("pipeline_version"),
            model_provenance=diag_result.get("provenance"),
        )
    except Exception as db_err:
        logger.warning(f"Could not record report path in database: {db_err}")

    return FileResponse(
        path=pdf_path,
        filename=os.path.basename(pdf_path),
        media_type="application/pdf"
    )


@api_router.get(
    "/reports/{analysis_id}",
    summary="Retrieve Generated PDF Report",
    description="Securely fetches a previously generated PDF report using its traceable analysis ID.",
    tags=["Reports"],
)
def get_report_by_analysis_id(
    analysis_id: str,
    _auth: Optional[str] = Depends(require_api_key),
):
    """Retrieves an existing PDF report securely with strict path-traversal prevention."""
    valid_id = validate_analysis_id(analysis_id)
    scan = get_scan_by_analysis_id(valid_id)
    if not scan:
        raise HTTPException(
            status_code=404,
            detail="Report not found for the requested analysis identifier.",
        )

    pdf_path = scan.get("pdf_path")
    if not pdf_path or not os.path.exists(pdf_path):
        raise HTTPException(
            status_code=404,
            detail="Report file is missing or has expired from local storage.",
        )

    # Verify path confinement within reports directory
    reports_dir = os.path.abspath(REPORTS_DIR)
    norm_pdf = os.path.abspath(pdf_path)
    if not norm_pdf.startswith(reports_dir):
        logger.error(f"Access violation: report path {pdf_path} outside reports directory.")
        raise HTTPException(status_code=403, detail="Access denied to requested report.")

    return FileResponse(
        path=norm_pdf,
        filename=os.path.basename(norm_pdf),
        media_type="application/pdf",
    )


@api_router.get(
    "/provenance/{analysis_id}",
    response_model=ProvenanceResponse,
    summary="Retrieve Analysis Provenance",
    description="Returns model architecture, weights digests, and pipeline configuration that produced the given analysis.",
    tags=["System"],
)
def get_analysis_provenance(
    analysis_id: str,
    _auth: Optional[str] = Depends(require_api_key),
) -> dict:
    """Retrieves immutable model and preprocessing provenance for a given analysis."""
    safe_aid = validate_analysis_id(analysis_id)
    prov = get_scan_provenance(safe_aid)
    if not prov:
        raise HTTPException(
            status_code=404,
            detail="Analysis record not found for the requested identifier.",
        )
    return prov


@api_router.get(
    "/history",
    response_model=HistoryResponse,
    summary="Patient Case History",
    description="Retrieves paginated scan history records from the audit database.",
    tags=["System"],
)
def get_patient_history(
    limit: int = Query(50, ge=1, le=100, description="Maximum records to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    _auth: Optional[str] = Depends(require_api_key),
) -> dict:
    """Secure paginated scan history endpoint."""
    total = get_scan_count()
    records = get_scans_paginated(limit=limit, offset=offset)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "scans": records,
    }


app.include_router(api_router, prefix="/api")
app.include_router(api_router, prefix="/api/v1")


# ------------------------------------------------------------------ #
# Mount Static Frontend (UI/UX Pro Max Workstation)
# ------------------------------------------------------------------ #
from fastapi.staticfiles import StaticFiles

_STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
if os.path.exists(_STATIC_DIR):
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
