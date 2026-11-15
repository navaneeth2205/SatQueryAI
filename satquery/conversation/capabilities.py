"""
SatQuery AI v2.0 - Capability Registry and Task Transparency Engine.

Records:
- Supported analytical tasks and required observation types
- Supported sensors, band configurations, and geospatial metadata
- Explicitly unsupported queries with honest limitations and alternatives
- Strict separation between verified inference and language model speculation
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class SensorModality(str, Enum):
    OPTICAL_RGB = "optical_rgb"
    OPTICAL_MULTISPECTRAL = "optical_multispectral"
    SAR_C_BAND = "sar_c_band"
    MULTIMODAL_OPTICAL_SAR = "multimodal_optical_sar"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CapabilitySpecification:
    """Rigorous specification of an analytical capability."""
    task_id: str
    display_name: str
    description: str
    is_supported: bool
    is_validated: bool
    supported_modalities: List[SensorModality]
    required_inputs: str              # e.g. "single_image", "temporal_pair"
    required_bands: List[str]         # e.g. ["Red", "Green", "Blue"]
    required_metadata: List[str]      # e.g. ["gsd_meters"] for metric area
    champion_model: str
    known_limitations: List[str]
    suggested_alternatives: Optional[str] = None


CAPABILITY_REGISTRY: Dict[str, CapabilitySpecification] = {
    "CHANGE_DETECTION": CapabilitySpecification(
        task_id="CHANGE_DETECTION",
        display_name="Surface Change Detection",
        description="Identifies physical land-surface alterations between co-registered bi-temporal satellite acquisitions.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL],
        required_inputs="temporal_pair",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=["spatial_alignment"],
        champion_model="Siamese ResNet-18 U-Net with scSE & 3-Way Test-Time Augmentation (v2.0)",
        known_limitations=[
            "Requires co-registered images acquired from comparable viewing angles.",
            "Extreme cloud cover, haze, or seasonal snow can cause spurious detections.",
            "Cannot determine political, regulatory, or economic cause of change without external non-satellite data."
        ],
        suggested_alternatives=None
    ),
    "LAND_COVER_CLASSIFICATION": CapabilitySpecification(
        task_id="LAND_COVER_CLASSIFICATION",
        display_name="Multi-Label Land Cover Classification",
        description="Categorizes biophysical surface types across 16 hierarchical Corine biomes.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL, SensorModality.MULTIMODAL_OPTICAL_SAR],
        required_inputs="single_image",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=[],
        champion_model="Class-Weighted LightGBM with 488 Spatial-Pyramid Multimodal Features (v2.0)",
        known_limitations=[
            "Optimized for Sentinel-2 European biome distribution (BigEarthNet-14k schema).",
            "Very small isolated features (<20m) may blend into surrounding background land cover.",
            "Standard RGB inputs utilize spectral proxy representations where infrared bands are omitted."
        ],
        suggested_alternatives=None
    ),
    "AREA_MEASUREMENT": CapabilitySpecification(
        task_id="AREA_MEASUREMENT",
        display_name="Geospatial Area Calculation",
        description="Calculates surface coverage in metric hectares / square kilometers when Ground Sampling Distance (GSD) is verified.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL],
        required_inputs="single_or_pair",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=["gsd_meters"],
        champion_model="Exact Connected-Component Polygon Integration",
        known_limitations=[
            "Standard web image uploads (PNG/JPEG) lack geospatial pixel spacing metadata unless provided by the user or extracted from GeoTIFF headers.",
            "When GSD is unavailable, the system reports exact pixel counts and clearly explains why square meters cannot be calculated."
        ],
        suggested_alternatives=None
    ),
    "IMAGE_DIAGNOSTICS": CapabilitySpecification(
        task_id="IMAGE_DIAGNOSTICS",
        display_name="Observation Quality & Spectral Diagnostics",
        description="Evaluates image dimensions, dynamic range, channel statistics, and NoData invalid pixel coverage.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL, SensorModality.SAR_C_BAND],
        required_inputs="single_or_pair",
        required_bands=[],
        required_metadata=[],
        champion_model="Deterministic Raster Diagnostics",
        known_limitations=[
            "Diagnostic metrics describe numerical image data and cannot repair corrupted or clipped sensor captures."
        ],
        suggested_alternatives=None
    ),
    "SINGLE_IMAGE_VQA": CapabilitySpecification(
        task_id="SINGLE_IMAGE_VQA",
        display_name="Single-Image Remote-Sensing VQA",
        description="Answers factual and presence/absence questions about terrain biomes and surface cover.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL],
        required_inputs="single_image",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=[],
        champion_model="RemoteSensingVQASpecialist (Spectral & Structural Grounded Reasoning)",
        known_limitations=[
            "Answers are grounded in macro-scale spectral and texture proxies; cannot identify micro-objects like individual cars or persons."
        ],
        suggested_alternatives=None
    ),
    "SCENE_CAPTIONING": CapabilitySpecification(
        task_id="SCENE_CAPTIONING",
        display_name="Scene Description & Captioning",
        description="Generates concise, physically-grounded natural language descriptions of the terrain layout.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL],
        required_inputs="single_image",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=[],
        champion_model="RemoteSensingVQASpecialist (Structured Spatial-Spectral Description)",
        known_limitations=[
            "Descriptions focus on dominant surface types and spatial heterogeneity, avoiding speculative subjective narration."
        ],
        suggested_alternatives=None
    ),
    "VISUAL_GROUNDING": CapabilitySpecification(
        task_id="VISUAL_GROUNDING",
        display_name="Text-Guided Visual Grounding",
        description="Localizes referred geographic features or altered zones with bounding boxes and coordinates.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.OPTICAL_RGB, SensorModality.OPTICAL_MULTISPECTRAL],
        required_inputs="single_image",
        required_bands=["Red", "Green", "Blue"],
        required_metadata=[],
        champion_model="TextGuidedGroundingSpecialist (Spatial Connected Component Bounding Box Grounding)",
        known_limitations=[
            "Localization resolves connected semantic clusters; bounding boxes reflect regional extents rather than polygon boundaries."
        ],
        suggested_alternatives=None
    ),
    "OPTICAL_SAR_FUSION": CapabilitySpecification(
        task_id="OPTICAL_SAR_FUSION",
        display_name="Multimodal Optical-SAR Joint Analysis",
        description="Jointly classifies terrain biomes using 488-D fused Optical multispectral and SAR radar backscatter features.",
        is_supported=True,
        is_validated=True,
        supported_modalities=[SensorModality.MULTIMODAL_OPTICAL_SAR],
        required_inputs="optical_sar_pair",
        required_bands=["Red", "Green", "Blue", "NIR", "VV", "VH"],
        required_metadata=[],
        champion_model="Class-Weighted LightGBM (488-D Multimodal Space)",
        known_limitations=[
            "Requires co-registered Sentinel-1 SAR and Sentinel-2 optical observations."
        ],
        suggested_alternatives=None
    ),
    # Explicitly Unsupported Capabilities:
    "3D_ELEVATION_RECONSTRUCTION": CapabilitySpecification(
        task_id="3D_ELEVATION_RECONSTRUCTION",
        display_name="3D Elevation & Building Mesh Generation",
        description="Reconstructs 3D building heights or Digital Surface Models (DSM).",
        is_supported=False,
        is_validated=False,
        supported_modalities=[],
        required_inputs="multi_angle_stereo_or_lidar",
        required_bands=[],
        required_metadata=["incidence_angle_pair", "ephemeris"],
        champion_model="None (Unsupported)",
        known_limitations=[
            "Monocular 2D satellite imagery cannot mathematically reconstruct 3D heights without stereo parallax or LiDAR."
        ],
        suggested_alternatives="SatQuery AI can perform 2D footprint change detection or land cover classification on your observation."
    ),
    "VEHICLE_PERSON_TRACKING": CapabilitySpecification(
        task_id="VEHICLE_PERSON_TRACKING",
        display_name="Sub-Meter Object & Individual Tracking",
        description="Detects individual vehicles, persons, or small consumer objects.",
        is_supported=False,
        is_validated=False,
        supported_modalities=[],
        required_inputs="very_high_resolution_aerial",
        required_bands=[],
        required_metadata=["gsd_sub_30cm"],
        champion_model="None (Unsupported)",
        known_limitations=[
            "Sentinel-2 10-meter ground resolution cannot resolve features smaller than a building or large road corridor."
        ],
        suggested_alternatives="We support regional infrastructure classification and urban fabric monitoring across 10m-60m scales."
    ),
    "REALTIME_WEATHER_FORECASTING": CapabilitySpecification(
        task_id="REALTIME_WEATHER_FORECASTING",
        display_name="Atmospheric Weather Forecasting",
        description="Predicts future meteorological trends or precipitation.",
        is_supported=False,
        is_validated=False,
        supported_modalities=[],
        required_inputs="geostationary_radiometer_series",
        required_bands=["Thermal_IR", "Water_Vapor"],
        required_metadata=[],
        champion_model="None (Unsupported)",
        known_limitations=[
            "SatQuery AI analyzes surface imagery, not dynamic atmospheric assimilation physics."
        ],
        suggested_alternatives="We can analyze surface snow cover, water presence, and vegetation drought indices."
    )
}


def get_capability(task_id: str) -> Optional[CapabilitySpecification]:
    return CAPABILITY_REGISTRY.get(task_id.upper())


def list_capabilities() -> List[Dict[str, Any]]:
    return [
        {
            "task_id": cap.task_id,
            "display_name": cap.display_name,
            "description": cap.description,
            "is_supported": cap.is_supported,
            "is_validated": cap.is_validated,
            "required_inputs": cap.required_inputs,
            "champion_model": cap.champion_model,
            "known_limitations": cap.known_limitations,
            "suggested_alternatives": cap.suggested_alternatives
        }
        for cap in CAPABILITY_REGISTRY.values()
    ]
