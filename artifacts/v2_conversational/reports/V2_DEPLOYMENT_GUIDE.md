# SatQuery AI v2.0: Deployment & Operation Guide

## 1. Quick Start

### 1.1 Prerequisites
- Python 3.10 – 3.13 (recommended: Python 3.11 with CUDA support, or Python 3.13 for standard CPU execution).
- NVIDIA GPU with $\ge 4\text{ GB}$ VRAM (e.g. GeForce RTX 2050) for hardware acceleration (optional; automatic fallback to CPU).

### 1.2 Installation
```bash
git clone https://github.com/Navaneeth-B-2005/SatQueryAI.git
cd SatQueryAI
git checkout feature/v2-conversational-ui
pip install -r requirements.txt
```

### 1.3 Running the Conversational Intelligence Server
```bash
# Launch on default port (5000 or 5005 if 5000 is occupied)
python -m satquery.demo.app

# Or specify a custom port
PORT=5005 python -m satquery.demo.app
```
Once launched, navigate to `http://127.0.0.1:5005` in any modern web browser.

---

## 2. API Reference

### `GET /api/v2/capabilities`
Returns the system capability specification registry, including supported tasks, constraints, and rejection explanations.

### `POST /api/v2/upload`
Uploads a custom satellite observation file.
- **Multipart Form Fields**:
  - `file`: Raster file (PNG, JPG, TIF, GeoTIFF)
  - `role`: `"t1"`, `"t2"`, or `"single"`
  - `session_id`: Client session identifier
  - `gsd_meters`: Optional known sensor resolution

### `POST /api/v2/load_preset`
Instant one-click mounting of authentic Sentinel-2 benchmark scenes.
- **JSON Body**: `{"scene_name": "beirut", "session_id": "session_123"}`
- **Available Presets**: `beirut`, `bordeaux`, `lasvegas`, `paris`, `dubai`, `valencia`.

### `POST /api/v2/chat`
Processes conversational queries with grounded model inference.
- **JSON Body**: `{"query": "What changed between these images?", "session_id": "session_123"}`
- **Response**: Contains `assistant_response`, `visual_evidence_type`, `visual_evidence_payload`, and `advanced_details`.

### `GET /api/v2/session/<session_id>`
Retrieves full conversational turns and bound observation metadata for the session.

---

## 3. GPU Hardware Configuration

For systems with NVIDIA GPUs (such as NVIDIA GeForce RTX 2050):
1. Ensure NVIDIA Driver $\ge 525$ and CUDA $\ge 12.0$ are installed.
2. In PyTorch-enabled environments (`torch.cuda.is_available() == True`), SatQuery AI automatically switches model computation to CUDA tensors.
3. Memory ceiling is constrained to $\le 2.2\text{ GB}$, running comfortably within a 4GB VRAM budget.
