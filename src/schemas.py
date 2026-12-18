"""
src/schemas.py
==============
Typed Pydantic v2 response models for the BrainTumorXAI REST API.

Enables self-documenting OpenAPI/Swagger schemas, strict contract validation,
and versioned (/api/v1) backward compatibility.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RootHealthResponse(BaseModel):
    status: str
    service: str
    liveness: bool
    ready: bool
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    ready: bool
    models_active: Dict[str, Any]
    pipeline_version: str


class ModelsTelemetryResponse(BaseModel):
    architecture: str
    classes: List[str]
    weights: Dict[str, float]
    explainable_ai: List[str]


class PredictResponse(BaseModel):
    analysis_id: Optional[str] = None
    timestamp: Optional[str] = None
    status: str = "COMPLETED"
    pipeline_version: Optional[str] = None
    provenance: Optional[Dict[str, Any]] = None
    tta_enabled: bool = False
    colormap: str = "jet"
    class_name: str
    confidence: float
    confidence_metric: str
    uncertainty_entropy: float
    uncertainty_metric: str
    is_tumor: bool
    location: str
    tumor_percentage: float
    severity: str
    severity_color: str
    inference_time_seconds: float
    prediction_breakdown: Dict[str, float]
    individual_model_breakdown: Dict[str, Dict[str, float]]
    filename: Optional[str] = None
    cache_hit: bool = False
    calibrated: bool = False
    temperature: float = 1.0
    gradcam_overlay_b64: Optional[str] = None
    gradcam_pp_overlay_b64: Optional[str] = None
    segmentation_b64: Optional[str] = None
    tumor_mask_b64: Optional[str] = None
    heatmap_raw_b64: Optional[str] = None
    heatmap_pp_raw_b64: Optional[str] = None
    img_cropped_b64: Optional[str] = None


class BatchResultItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    queue_index: int
    filename: str
    status: str
    is_tumor: bool = False
    confidence: float = 0.0
    severity: str = "N/A"
    status_code: Optional[int] = None
    error: Optional[str] = None


class BatchPredictResponse(BaseModel):
    batch_id: str
    total_files: int
    completed_count: int
    failed_count: int
    high_priority_count: int
    results: List[BatchResultItem]


class ProvenanceResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    analysis_id: str
    model_provenance: Optional[Dict[str, Any]] = None


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    scans: List[Dict[str, Any]] = Field(default_factory=list)
