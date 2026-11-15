"""
SatQuery AI v2.0 - Image Upload & Preprocessing Engine (Specialist 4).

Features:
- Secure multi-format ingest: PNG, JPEG, TIFF, GeoTIFF
- Session-isolated filesystem sandboxing
- Path traversal prevention & format validation
- GeoTIFF resolution / GSD extraction where present
- NoData / invalid pixel masking
- Automatic downsampled thumbnail generation for web previews
"""

import base64
import io
import os
from pathlib import Path
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from satquery.conversation.capabilities import SensorModality

REPO_ROOT = Path(__file__).resolve().parents[2]
UPLOADS_BASE_DIR = REPO_ROOT / "artifacts" / "v2_conversational" / "uploads"
UPLOADS_BASE_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB limit per file
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent directory traversal or script injection."""
    # Strip any directory components across Windows and POSIX separators
    base_name = filename.replace("\\", "/").split("/")[-1]
    # Remove all dangerous non-alphanumeric characters except dot and hyphen
    clean = re.sub(r'[^a-zA-Z0-9_\.\-]', '_', base_name)
    # Strip any consecutive dots or leading dots/underscores
    clean = re.sub(r'\.+', '.', clean)
    clean = clean.lstrip('.').strip('_')
    return clean or f"image_{uuid.uuid4().hex[:8]}.png"


class UploadedObservation:
    """Structured representation of an uploaded satellite observation."""

    def __init__(
        self,
        observation_id: str,
        session_id: str,
        role: str,  # "single", "t1" (before), "t2" (after)
        original_name: str,
        stored_path: Path,
        width: int,
        height: int,
        channels: int,
        modality: SensorModality,
        gsd_meters: Optional[float] = None,
        has_geotiff_meta: bool = False,
        nodata_fraction: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.observation_id = observation_id
        self.session_id = session_id
        self.role = role
        self.original_name = original_name
        self.stored_path = stored_path
        self.width = width
        self.height = height
        self.channels = channels
        self.modality = modality
        self.gsd_meters = gsd_meters
        self.has_geotiff_meta = has_geotiff_meta
        self.nodata_fraction = nodata_fraction
        self.metadata = metadata or {}

    def to_thumbnail_base64(self, max_dim: int = 256) -> str:
        """Generate base64 thumbnail for rich UI rendering."""
        try:
            with Image.open(self.stored_path) as img:
                img_rgb = img.convert("RGB")
                img_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img_rgb.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                return f"data:image/jpeg;base64,{b64}"
        except Exception:
            return ""

    def load_as_array(self) -> np.ndarray:
        """Load image as uint8 or float32 NumPy array."""
        with Image.open(self.stored_path) as img:
            arr = np.array(img)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
            elif arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[:, :, :3]
            return arr

    def to_dict(self) -> Dict[str, Any]:
        thumb = self.to_thumbnail_base64()
        return {
            "observation_id": self.observation_id,
            "session_id": self.session_id,
            "role": self.role,
            "original_name": self.original_name,
            "filename": self.original_name,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "modality": self.modality.value,
            "gsd_meters": self.gsd_meters,
            "has_geotiff_meta": self.has_geotiff_meta,
            "nodata_fraction": round(self.nodata_fraction, 4),
            "thumbnail_url": thumb,
            "thumbnail_base64": thumb
        }


class UploadManager:
    """Manages secure upload, inspection, and lifecycle of user satellite imagery."""

    def __init__(self, base_dir: Path = UPLOADS_BASE_DIR):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_dir(self, session_id: str) -> Path:
        s_dir = self.base_dir / session_id
        s_dir.mkdir(parents=True, exist_ok=True)
        return s_dir

    def process_file_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        session_id: str,
        role: str = "single",
        gsd_hint: Optional[float] = None
    ) -> UploadedObservation:
        """
        Validate, parse, and persist uploaded image bytes into a session-isolated directory.
        """
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Uploaded file exceeds maximum allowable size of {MAX_UPLOAD_BYTES // (1024*1024)}MB.")

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"File extension '{ext}' is unsupported. Allowed formats: PNG, JPG, JPEG, TIF, TIFF.")

        clean_name = sanitize_filename(filename)
        obs_id = f"obs_{uuid.uuid4().hex[:12]}"
        target_dir = self._get_session_dir(session_id)
        target_path = target_dir / f"{obs_id}_{clean_name}"

        # Write to sandboxed path
        with open(target_path, "wb") as f:
            f.write(file_bytes)

        # Inspect raster headers
        try:
            with Image.open(target_path) as img:
                w, h = img.size
                channels = len(img.getbands())
                raw_mode = img.mode
                
                # Check for NoData / zero mask
                arr = np.array(img)
                zero_count = int(np.sum(arr == 0))
                total_vals = int(arr.size)
                nodata_frac = float(zero_count / max(1, total_vals))
        except Exception as e:
            if target_path.exists():
                target_path.unlink()
            raise ValueError(f"Corrupted or invalid raster format: {e}")

        # Check for GeoTIFF tags if TIFF
        has_geotiff = False
        detected_gsd = gsd_hint
        if ext in {".tif", ".tiff"}:
            try:
                import tifffile
                with tifffile.TiffFile(target_path) as tif:
                    if tif.geotiff_metadata:
                        has_geotiff = True
                        # If ModelPixelScaleTag is present: [scaleX, scaleY, scaleZ]
                        scale = tif.geotiff_metadata.get("ModelPixelScale")
                        if scale and len(scale) >= 1:
                            detected_gsd = float(scale[0])
            except Exception:
                pass

        # Determine modality
        if channels >= 4:
            modality = SensorModality.OPTICAL_MULTISPECTRAL
        elif "SAR" in clean_name.upper():
            modality = SensorModality.SAR_C_BAND
        else:
            modality = SensorModality.OPTICAL_RGB

        obs = UploadedObservation(
            observation_id=obs_id,
            session_id=session_id,
            role=role,
            original_name=filename,
            stored_path=target_path,
            width=w,
            height=h,
            channels=channels,
            modality=modality,
            gsd_meters=detected_gsd,
            has_geotiff_meta=has_geotiff,
            nodata_fraction=nodata_frac,
            metadata={
                "raw_mode": raw_mode,
                "file_size_bytes": len(file_bytes),
                "extension": ext
            }
        )
        return obs
