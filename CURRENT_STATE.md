# BrainTumorXAI — Current State Checkpoint

**Last Updated**: 2026-12-19  
**Current Branch**: `main`  
**Overall Status**: Stable / Operational / Production-Ready Local Workstation & One-Command Docker  

---

## 1. Verified Implemented Features

All listed features have been cross-verified against the active codebase and automated test suite:

- [x] **Batch MRI Upload & Triage Queue (Task 2.2)**:
  - Backend `POST /api/predict/batch` endpoint (`src/api.py`) supporting up to 20 files per batch with per-file error isolation and clinical triage sorting (`High` → `Moderate` → `Low` → `Uncertain` → `Normal`).
  - Multi-file drag-and-drop/picker support, `"Queue All 4"` benchmark loader, live progress bar, and severity-sorted Batch Triage Queue in the PACS sidebar (`static/index.html`, `static/css/style.css`, `static/js/app.js`).
  - Click-to-inspect queued studies directly in the Quad-View Saliency Viewport without duplicating history rows.
- [x] **One-Command Docker Setup & Automated Model Provisioning**:
  - `docker compose up --build` launches the full PACS Clinical Workstation with zero manual weight downloads.
  - Dedicated `brain-tumor-models` volume prevents empty host directory masking and caches Phase 3 models (`convnext_full_best.keras`, `inception_full_best.keras`, `densenet_full_best.keras`).
  - Persistent host storage mounts for `./data` (SQLite database) and `./reports` (clinical PDF reports).
  - Standalone Docker CLI support (`docker build -t brain-tumor-xai . && docker run -d -p 8000:8000 ...`).
  - Clear, user-friendly Docker quickstart instructions updated in `README.md`.
- [x] **Automated Model Weight Provisioning & Low-Memory Optimization**:
  - Official GitHub Release `v3.0.0` distribution for Phase 3 weights (`convnext_full_best.keras`, `inception_full_best.keras`, `densenet_full_best.keras`).
  - Automated downloader `scripts/download_models.py` with chunk streaming and atomic rename.
  - Asynchronous background model initialization in FastAPI `lifespan` allowing sub-second port binding for Render health scans.
  - Eliminated eager model execution at import time and removed redundant ConvNeXt Grad-CAM duplicate sub-models to drastically reduce memory usage.
  - Switched to `tensorflow-cpu` and `opencv-python-headless` with `MALLOC_ARENA_MAX=2` to eliminate GPU library overhead and prevent OOM on memory-limited containers.
  - Container volume hardening: excluded `/app/models` from Dockerfile `VOLUME` to prevent anonymous mount masking and granted non-root `appuser` permissions.
  - Lightweight process liveness probe `GET /health` with instantaneous (<1ms) response, zero inference, and component readiness detection (`src/api.py`).
  - Automated health monitor engine (`src/monitor.py`) featuring exponential backoff, retry handling, latency telemetry, single-instance lock guard, and interruptible sleep.
  - Standalone monitor CLI script (`scripts/monitor.py`) with signal traps and configurable intervals.
  - Opt-in embedded lifespan monitoring via `ENABLE_KEEP_ALIVE=true` in `src/api.py`.
  - Comprehensive unit test suite (`tests/test_health_and_monitor.py`, 20 tests, 96% coverage).
- [x] **Heterogeneous Tri-Ensemble Classification Engine**:
  - Models: ConvNeXt-Small (45%), InceptionV3 (35%), DenseNet121 (20%).
  - Soft-voting ensemble with confidence estimation and fallback mechanisms (`src/inference.py`).
  - 4 classes supported: No Tumor, Glioma, Meningioma, Pituitary.
- [x] **Anatomically Constrained Explainability (XAI)**:
  - Brain-Masked Grad-CAM and Grad-CAM++ with Hadamard tissue gating (`src/inference.py`).
  - Full-resolution coordinate re-mapping preserving scan geometry (`src/processor.py`).
- [x] **Multi-Layer Quad-View Saliency Viewport**:
  - Independent transparent overlay canvases for heatmap and segmentation rendering (`static/js/app.js`).
  - Dynamic client-side colormap switching (*Jet*, *Turbo*, *Inferno*, *Viridis*).
  - Real-time interactive ROI cutoff threshold slider.
  - Ghosting-free anatomical underlay alignment.
- [x] **Morphological Lesion Boundary & Triage**:
  - Weakly-supervised lesion segmentation with Otsu thresholding and morphological opening/closing (`src/processor.py`).
  - Quantitative tumor area measurement (mm² and percentage of brain area).
  - Automated anatomical location (lobe + hemisphere) and severity classification.
- [x] **Clinical PDF Diagnostic Report Generation**:
  - Automated multi-planar report generation using ReportLab (`src/report_generator.py`).
  - Patient demographics, scan metadata, confidence breakdowns, and XAI figures.
- [x] **Data Persistence & Audit Logging**:
  - SQLite case history logging with SHA-256 provenance hashes (`src/database.py`).
  - Paginated patient history view in Settings (`static/js/app.js`).
- [x] **PACS Workstation Interface**:
  - Streamlined modern header with live engine status telemetry and theme toggle (`static/index.html`).
  - Strict compliance with [`.agents/rules/uiux-designing-rule.md`](file:///home/bhola-dev58/colledge%20project/Brain_Tumor_Project/.agents/rules/uiux-designing-rule.md).
- [x] **API Security & Validation**:
  - File upload sanitization, magic-byte MIME type validation, dimension limits (`src/security.py`).
  - Rate limiting and optional API key enforcement.

---

## 2. Recently Completed Work

- **Non-MRI OOD Guard & Softmax Temperature Scaling (2026-12-19)**:
  - `src/processor.py`: added `O(H*W)` vectorized `validate_mri_ood()` guard rejecting high-saturation color non-MRI uploads (and optional blank/uniform frames via `O(N)` `bincount` Shannon entropy).
  - `src/config.py` & `src/inference.py`: added `ENSEMBLE_TEMPERATURE`, `O(C)` log-sum-exp `calibrate_probabilities()`, and `O(N)` vectorized `compute_ece()`; `predict_tumor_logic()` reports `calibrated`, `temperature`, and calibrated `confidence_metric`.
  - `src/api.py` & `src/schemas.py`: enforced `validate_mri_ood()` before inference (`HTTP 422` + `ood_rejected` metric) and exposed `temperature` in `PredictResponse`.
  - `tests/test_ood_and_calibration.py`: **NEW** — 8 tests verifying sample MRI acceptance, color/blank OOD rejection, HTTP `422` + `/metrics`, temperature smoothing, and ECE calculation.
  - Validation (2026-12-19): `./venv/bin/flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics` → `0`; `./venv/bin/pytest tests/ -q --cov=src --cov-fail-under=80` → `318 passed, 1 skipped in 92.05s` (`84.80%` total coverage).

- **Prometheus `/metrics` Observability, CI Coverage Gate & Docker Smoke Check (2026-12-19)**:
  - `src/metrics.py`: **NEW** — thread-safe Prometheus 0.0.4 metrics registry using `bisect.bisect_left` (`O(log B)`) latency histogram buckets, HTTP/inference outcome counters, class prediction counters, cache hit/miss gauges, and `429` rate-limit rejection counter.
  - `src/api.py` & `src/security.py`: exposed public `GET /metrics` endpoint and wired HTTP/inference/rate-limit telemetry hooks.
  - `.github/workflows/ci.yml`: enforced `--cov-fail-under=80` in `quality-and-tests` and added `docker-smoke-test` job (`docker build` + `/health` container liveness probe).
  - `tests/test_metrics_and_ci.py`: **NEW** — 2 tests verifying Prometheus exposition formatting and CI YAML contract.
  - Validation (2026-12-19): `./venv/bin/pytest tests/ -q --cov=src --cov-fail-under=80 --ignore=tests/test_inference.py --ignore=tests/test_full_stack.py` → `295 passed in 67.85s` (`84.49%` total coverage).

- **Content-Addressable SHA-256 LRU Cache & Sliding-Window Rate Limiting (2026-12-19)**:
  - `src/cache.py`: **NEW** — thread-safe `O(1)` `InferenceLRUCache` backed by `collections.OrderedDict` with TTL expiration and SHA-256 payload keys (`make_cache_key`).
  - `src/security.py`: added `O(1)` amortized `SlidingWindowRateLimiter` using monotonic `collections.deque` buckets and periodic stale-bucket sweeping, plus `require_rate_limit()` dependency returning HTTP `429` with `Retry-After` & `X-RateLimit-*` headers.
  - `src/api.py`: integrated cache lookup/storage in `_execute_scan_pipeline()` and rate limiting on `/predict`, `/predict/batch`, and `/report`.
  - `tests/conftest.py` & `tests/test_cache_and_ratelimit.py`: **NEW** — autouse isolation fixture + 5 unit/API tests covering LRU eviction, TTL, SHA-256 cache hits, and `429` enforcement.
  - Validation (2026-12-19): `./venv/bin/pytest tests/test_cache_and_ratelimit.py tests/test_batch_triage.py tests/test_api_v1_and_schemas.py tests/test_api_security.py -q` → `30 passed in 11.37s`.

- **API Versioning, Pydantic Schemas & Async Inference Offloading (2026-12-19)**:
  - `src/schemas.py`: **NEW** — typed Pydantic v2 response models (`RootHealthResponse`, `HealthResponse`, `ModelsTelemetryResponse`, `PredictResponse`, `BatchPredictResponse`, `ProvenanceResponse`, `HistoryResponse`).
  - `src/api.py`: mounted `api_router` under both `/api` (backward-compatible) and `/api/v1` with `response_model=...`, and offloaded CPU-bound `predict_tumor_logic` and `generate_pdf_report` via `asyncio.to_thread()`.
  - `tests/test_api_v1_and_schemas.py`: **NEW** — 3 tests verifying `/api/v1` parity, OpenAPI typed components, and response payloads.
  - Validation (2026-12-19): `./venv/bin/pytest tests/test_api_v1_and_schemas.py tests/test_api_security.py tests/test_batch_triage.py tests/test_prediction_traceability.py -q` → `40 passed in 12.78s`.

- **Task 2.2 — Batch MRI Upload & Triage Queue (2026-12-19)**:
  - `src/api.py`: refactored single-scan inference into `_execute_scan_pipeline()` + `_serialize_prediction_payload()`, and added `POST /api/predict/batch` (`MAX_BATCH_FILES = 20`) with per-file error isolation and `_get_triage_sort_key()` clinical severity ranking.
  - `static/index.html` & `static/css/style.css`: enabled `multiple` file input, added PACS sidebar Batch Triage Queue section (`.triage-queue-list`, `.triage-progress-wrap`, `.triage-badge--*`) using strictly manual CSS without inline styles or icon borders.
  - `static/js/app.js`: added `enqueueBatchFiles()`, `runBatchTriageQueue()`, `sortTriageQueue()`, `selectQueueItem()`, `removeQueueItem()`, `clearTriageQueue()`, and `"Queue All 4"` benchmark handler.
  - `tests/test_batch_triage.py`: **NEW** — 5 tests verifying batch severity sorting, error isolation, visual overlay flag, batch max limit, and UI DOM hooks.
  - Validation (2026-12-19): `node --check static/js/app.js` → `JS_OK`; `./venv/bin/flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics` → `0`; `./venv/bin/pytest tests/ -q` → `300 passed, 1 skipped in 141.86s` (`test_full_stack.py` skipped when server is not running).

- **Frontend Saliency Gradient, Probability Mapping & History MRN Fixes (2026-12-19)**:
  - `static/js/app.js`: added `getClassProb()` resolver in `renderProbabilities()` to match both full API keys (`Glioma Tumor`, `Meningioma Tumor`, `Pituitary Tumor`, `No Tumor`) and short aliases, eliminating `0.00%` probability bar mismatches.
  - `static/js/app.js` & `static/index.html`: changed default ROI cutoff from `Top 30%` (`min="10" max="60"`) to `Top 70%` (`min="10" max="95"`, aligned with `GRADCAM_CLEAN_THRESHOLD = 0.30`) and added a smooth alpha ramp in `blendHeatmapToCanvas()` so Grad-CAM/Grad-CAM++ render full thermal gradients rather than flat red blobs.
  - `static/js/app.js`: updated `appendHistoryRow()` to use `#rep-patient-id` or `data.analysis_id` (HTML-escaped) instead of a random generated MRN.
  - Validation (2026-12-19): `node --check static/js/app.js` → `JS_SYNTAX_OK`; `./venv/bin/pytest tests/ -q` → `295 passed, 1 skipped in 98.70s` (83% coverage; `test_full_stack.py` skipped when server is not running).

- **CI Regression Fix (2026-11-06)**:
  - Root cause from Actions job `127958931599`: `tests/test_prediction_traceability.py::TestModelAndPipelineProvenance::test_model_provenance_sanitizes_internal_file_paths` failed because missing artifact placeholder `"N/A"` contains `/`.
  - `src/inference.py`: updated missing provenance artifact fallback from `"N/A"` to `"UNKNOWN"` for ConvNeXt, Inception, and DenseNet entries to preserve path-sanitization invariant.
  - Validation (2026-11-06): `python -m pytest tests/test_prediction_traceability.py -q` → `15 passed`; `python -m flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics` → `0`.

- **HiDevs Audit Improvements (2026-11-06)**:
  - `requirements-dev.txt`: added `httpx2>=0.28.0` and `pip-audit>=2.7.0` as dev dependencies.
  - `pytest.ini`: added `--cov=src --cov-report=term-missing --cov-report=xml:coverage.xml` to `addopts`.
  - `tests/test_logger.py`: **NEW** — 13 unit tests covering `src/logger.py` (100% module coverage achieved).
  - `tests/test_database_edge_cases.py`: **NEW** — 27 unit tests covering `src/database.py` edge cases (init idempotency, FAILED status overrides, provenance serialisation, pagination, ordering).
  - `.env.example`: **NEW** — comprehensive environment variable template documenting all 14 configurable variables with safe defaults.
  - `pyproject.toml`: **NEW** — PEP 517 project metadata and optional dev dependency group.
  - `.github/workflows/ci.yml`: enhanced with `--cov` coverage reporting, artifact upload, and second `security-audit` job using `pip-audit`.
- **Commit `1963cd6`**: `style: declutter interface header and retain essential telemetry controls`
  - Removed static non-functional marketing badges (`SOTA Tri-Ensemble`, `Grad-CAM`, `PDF Clinical Reports`).
  - Removed placeholder profile badge (`Dr. Alex Johnson`).
  - Removed redundant header export button (canonical PDF report action lives in the Reports tab).
  - Streamlined theme toggle into a sleek icon button and compacted telemetry indicator to `"Engine Online"`.
- **Commit `f4b6e5f`**: `fix: resolve dual-layer viewport misalignment and image ghosting`
  - Updated `extract_brain_region_bounds()` in `src/processor.py` to return bounding coordinates `(x1, y1, x2, y2)`.
  - Remapped Grad-CAM, Grad-CAM++, and segmentation masks back to full original image space `(h_orig, w_orig)`.
  - Serialized `tumor_mask_b64` in `src/api.py` and rendered transparent overlays in `static/js/app.js`.
- **Commit `59f456a`**: `feat: add dynamic colormap and roi cutoff rendering to viewport`
  - Interactive colormap selection and threshold updates rendered entirely on canvas without re-querying the API.

---

## 3. Historical Test Baseline

> [!NOTE]
> **Historical Record**: The test outcome below was verified on **2026-10-25 at 21:36 local time**. It documents the baseline health of the codebase at that checkpoint and must **not** be presented as real-time proof of subsequent or uncommitted code changes until targeted tests are executed.

- **Verification Date**: 2026-12-19 02:30:15 (local)
- **Command Executed**: `./venv/bin/pytest tests/ -q --cov=src --cov-fail-under=80`
- **Recorded Output**:
  ```text
  ================== 318 passed, 1 skipped in 92.05s (0:01:32) ===================
  ```
- **Recorded Pass Rate**: 100% (318/318 executed passed, 1 skipped; 84.80% total coverage).
- **Verified Test Modules**:
  - `test_api_security.py` (17 tests)
  - `test_api_v1_and_schemas.py` (3 tests)
  - `test_batch_triage.py` (5 tests)
  - `test_cache_and_ratelimit.py` (5 tests)
  - `test_database_edge_cases.py` (24 tests)
  - `test_deployment_config.py` (7 tests)
  - `test_dicom_and_api_edge_cases.py` (12 tests)
  - `test_dicom_study_series.py` (17 tests)
  - `test_download_models.py` (2 tests)
  - `test_ensemble_and_uncertainty.py` (21 tests)
  - `test_explainability_and_segmentation.py` (24 tests)
  - `test_full_stack.py` (1 skipped)
  - `test_health_and_monitor.py` (20 tests)
  - `test_inference.py` (15 tests)
  - `test_inference_edge_cases.py` (11 tests)
  - `test_logger.py` (16 tests)
  - `test_logging_observability.py` (7 tests)
  - `test_metrics_and_ci.py` (2 tests)
  - `test_model_failures.py` (10 tests)
  - `test_mri_input_validation.py` (24 tests)
  - `test_ood_and_calibration.py` (8 tests)
  - `test_prediction_traceability.py` (15 tests)
  - `test_processor.py` (20 tests)
  - `test_processor_edge_cases.py` (18 tests)
  - `test_reporting_and_db_resilience.py` (6 tests)
  - `test_reporting_safety.py` (9 tests)

---

## 4. Known Bugs, Limitations & Constraints

1. **Volumetric DICOM MPR**: The current DICOM loader handles single-slice DICOMs and parses multi-frame metadata, but 3D multi-planar reconstruction (MPR) volume rendering in the browser is not yet implemented.
2. **EffNet Weight Inactive**: `EFFNET_VOTE_WEIGHT` is set to `0.00` in `src/config.py` as ConvNeXt, Inception, and DenseNet yield the optimal ensemble accuracy.
3. **Running Process Guardrail**: Do not execute commands that attempt to start the server (`python app.py` / `python scripts/run_api.py`) as the server is already managed externally.
4. **Git Push Guardrail**: Never run `git push` directly; print the command for the user.

---

## 5. Next Actionable Development Task

- **Pending Work Reference**: All pending work and future tasks are tracked exclusively in [`TASKS.md`](file:///home/bhola-dev58/colledge%20project/Brain_Tumor_Project/TASKS.md).
- **Mandatory Agent Check**: Before planning or proposing any development task, the agent MUST consult [`TASKS.md`](file:///home/bhola-dev58/colledge%20project/Brain_Tumor_Project/TASKS.md) Section 2 ("Pending Tasks") and select an existing tracked item. The agent must never invent new development tasks outside `TASKS.md` without explicit user confirmation.
- **Current Active Queue Item**: Task 2.3 — Multi-Frame DICOM Volumetric MPR Viewer (see `TASKS.md`).
