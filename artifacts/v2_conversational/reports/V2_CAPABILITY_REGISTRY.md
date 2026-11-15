# SatQuery AI v2.0 - Capability Registry & Analytical Scope
**Document ID:** `V2_CAPABILITY_REGISTRY.md`  
**Date:** 2026-11-15  
**Domain Specialist:** Specialist 5 (Analytical Tool Orchestration) & Specialist 10 (Integration & QA)  
**Status:** VALIDATED & COMPLIANT  

---

## 1. Transparency Mandate

In strict accordance with Master Directive Section 7 (*Model and Capability Transparency*):
- No analytical capability is advertised simply because a Vision-Language Model or chatbot can discuss it.
- Grounded factual answers are generated exclusively through validated specialist models or mathematically verified image processing algorithms.
- Unsupported tasks return an honest explanation detailing why the capability cannot be performed with the uploaded data, accompanied by supported alternatives.

---

## 2. Capability Registry Matrix

| Capability / Task ID | Analytical Category | Status | Champion Model / Engine | Required Input Type | Accepted Sensor Bands | Geospatial Metadata Needed | Known Physical Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CHANGE_DETECTION`** | Bi-temporal alteration | **SUPPORTED** (Validated) | Siamese ResNet-18 U-Net + 3-Way TTA ($\tau=0.45$) | Pair (T1 & T2) | Optical RGB / Multispectral (Sentinel-2) | Spatial co-registration | Extreme cloud cover or haze can introduce false alarms. Does not determine political/economic causes of change. |
| **`LAND_COVER_CLASSIFICATION`** | Biophysical surface mapping | **SUPPORTED** (Validated) | Class-Weighted LightGBM + 488 Multimodal Pyramids | Single Scene (T1) | Optical RGB, Multispectral, Dual-Pol SAR (VV/VH) | None | Features $<20\text{m}$ blend into regional background. Non-European biomes mapped to nearest Corine analogue. |
| **`AREA_MEASUREMENT`** | Quantitative spatial sizing | **SUPPORTED** (Validated) | Connected-Component Geometric Integration | Single or Pair | Any valid raster | `gsd_meters` (e.g. 10m for S2) | Standard PNG/JPEG files lack geospatial scaling. Metric calculations execute **only** when GSD is verified; otherwise exact pixel counts are reported. |
| **`IMAGE_DIAGNOSTICS`** | Sensor quality assessment | **SUPPORTED** (Validated) | Deterministic Raster Statistics Engine | Single or Pair | Any valid raster | Dimension & depth headers | Reports data fidelity without altering clipped or saturated sensor values. |
| **`3D_ELEVATION_RECONSTRUCTION`**| 3D mesh / DSM generation | **UNSUPPORTED** | None | Multi-view stereo / LiDAR | Stereo optical | Ephemeris & incidence angles | Monocular 2D satellite images lack mathematical parallax required to compute true elevation. |
| **`VEHICLE_PERSON_TRACKING`** | Sub-meter object detection | **UNSUPPORTED** | None | Aerial sub-30cm imagery | RGB / Video | High-rate temporal sampling | Sentinel-2 10-meter ground resolution cannot resolve individual vehicles or humans. |
| **`REALTIME_WEATHER_FORECASTING`**| Atmospheric modeling | **UNSUPPORTED** | None | Geostationary sounding | Thermal IR & Vapor | Vertical atmospheric profiles | SatQuery AI analyzes terrestrial surface reflections, not dynamic atmospheric fluid physics. |

---

## 3. Strict Boundary Enforcement Invariants

1. **Optical vs. SAR Discrimination**: Ordinary 3-channel RGB images will never be silently processed as multispectral 12-band or synthetic aperture radar (SAR) backscatter data.
2. **Metric Integrity**: When a user asks "How many square kilometers changed?", the system checks for `gsd_meters`. If `gsd_meters` is present (e.g., 10m/pixel), it computes:
   $$\text{Area} = N_{\text{changed\_pixels}} \times (\text{GSD})^2 / 10^6 \text{ km}^2$$
   If no GSD is attached, the system reports the exact pixel count ($N_{\text{pixels}}$) and percentage of valid image area, explicitly informing the user: *"To calculate exact metric square kilometers, ground sampling distance (GSD) metadata is required."*
3. **Causal Attribution Guard**: When a user asks *"Why did this area change?"*, the system reports observed visual signatures (e.g., *"Reduction in green vegetation reflectance and increased high-contrast rectilinear reflectance consistent with earthworks or structural construction"*), but explicitly refuses to hypothesize unverified geopolitical, legal, or corporate motivations.
