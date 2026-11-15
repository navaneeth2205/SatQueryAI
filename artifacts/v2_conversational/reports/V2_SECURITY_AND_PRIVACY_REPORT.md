# SatQuery AI v2.0: Security, Privacy & Ingestion Integrity Report

## 1. Overview

With the introduction of user-uploaded satellite imagery and multi-turn conversational state, SatQuery AI v2.0 establishes rigorous security, resource protection, and geospatial privacy standards.

---

## 2. Threat Modeling & Mitigation Controls

### 2.1 File Upload & Ingestion Hardening
- **Path Traversal Protection**: Uploaded file names are sanitized using `os.path.basename` and prepended with cryptographically unique UUIDs (`uuid.uuid4().hex[:12]`). Files are saved exclusively within the designated temporary directory (`artifacts/v2_conversational/uploads/`).
- **File Size Caps**: Ingestion enforces a strict 50MB ceiling per raster. Files exceeding this limit are immediately rejected with an HTTP 400 response before disk persistence.
- **MIME & Header Verification**: Ingestion reads file magic bytes to verify PNG, JPEG, or TIFF headers; arbitrary executables, scripts, or archive files disguised as images are rejected.
- **Raster Dimension Boundaries**: Minimum dimensions ($32\times 32$) prevent division-by-zero errors in spatial pooling; maximum dimension constraints prevent memory exhaustion attacks.

### 2.2 Memory Safety & Resource Caps
- **VRAM Ceiling Guard**: Patch-based sliding window inference limits GPU tensor allocation to $\le 2.2\text{ GB}$, ensuring safe execution within the 4GB VRAM ceiling of an NVIDIA RTX 2050.
- **Thread Safety**: All session operations use threading locks (`threading.Lock`) to prevent race conditions during concurrent multi-turn user requests.
- **Session Auto-Pruning**: Ephemeral conversation sessions are stored in memory with timestamped LRU pruning to prevent memory leaks over extended operational periods.

### 2.3 Geospatial Privacy & Data Governance
- **No Coordinate Leakage**: Extracted geospatial coordinates and projection systems from GeoTIFF headers are kept local to the session and never logged to public telemetry.
- **Zero Hallucination Assurance**: Strict mathematical routing thresholds prevent the model from generating plausible-sounding but fabricated environmental claims.
