# SatQuery AI — Benchmark & Training Datasets Reference Document
**Project:** SatQuery AI (SIH26167 — ISRO Space Technology)  
**System:** Interactive Vision-Language Assistant for Multimodal Remote-Sensing Image Analysis  
**Date:** November 2026  
**Document Purpose:** Official Dataset Provenance, Repository URLs, Sensor Modalities, and Benchmark Specifications for Submission Portals.

---

## 1. Master Dataset Summary Table

| Capability / Task | Benchmark Dataset | Modality / Sensor | Split / Scale | Primary Dataset URL |
| :--- | :--- | :--- | :--- | :--- |
| **Land Cover Classification & Optical-SAR Fusion** | **BigEarthNet-14k (MM)** | Sentinel-2 Optical (12 bands) + Sentinel-1 SAR (VV/VH) | 10,428 patches (7,180 train / 3,248 test) | https://huggingface.co/datasets/narendraaironi/bigearthnet-14k |
| **Bitemporal Change Detection & Area Calculation** | **OSCD (Onera Change Detection)** | Sentinel-2 MSI Optical Pairs (10m GSD, B2/B3/B4/B8) | 24 Megapixel Scenes (14 train / 10 held-out) | https://huggingface.co/datasets/blanchon/OSCD_RGB |
| **Visual Grounding & Discrete Object Counting** | **DIOR-RSVG** | High-Res Optical Satellite (0.5m–2m GSD, 20 Classes) | 38,320 Referring Queries (17,402 scenes) | https://huggingface.co/datasets/pzhang1990/DIOR-RSVG |
| **Remote Sensing Scene Captioning** | **RSICD** | High-Res Aerial & Satellite Optical (30 Classes) | 10,921 Images / 54,605 Reference Captions | https://huggingface.co/datasets/arampacha/rsicd |
| **Remote Sensing Visual Question Answering (VQA)** | **RSVQA (LR & HR)** | Sentinel-2 Multispectral & Aerial Optical Imagery | 10,600 Q&A Pairs (1,200 val / 2,000 test) | https://zenodo.org/records/6344334 |
| **End-to-End System Benchmark** | **SatQuery E2E Benchmark** | Multimodal, Multi-Task Curated Validation/Test Suite | 100 Validation / 100 Test Scenarios | Local Repository (`artifacts/benchmarks/`) |

---

## 2. Detailed Dataset Specifications

### 2.1 BigEarthNet-14k (Multimodal SAR & Optical Land Cover)
- **Description:** Multi-sensor benchmark comprising paired Sentinel-2 (optical multispectral) and Sentinel-1 (dual-polarization VV+VH C-band SAR) image patches, mapped to the standard 16-class reBEN taxonomy.
- **Sensor Modality:** 12 Sentinel-2 MSI spectral bands + 2 Sentinel-1 SAR polarimetric backscatter channels.
- **Primary Endpoint:** https://huggingface.co/datasets/narendraaironi/bigearthnet-14k
- **Official Benchmark Portal:** https://bigearth.net/
- **License:** CDLA-Permissive-1.0 (Open Academic & Commercial Research).

### 2.2 OSCD — Onera Satellite Change Detection
- **Description:** Pixel-level registered bi-temporal Sentinel-2 optical imagery across 24 global cities specifically designed to evaluate surface change detection algorithms without synthetic artifacts.
- **Sensor Modality:** 10m Ground Sampling Distance (GSD) Optical bands (B2 Blue, B3 Green, B4 Red, B8 Near-Infrared).
- **Primary Endpoint:** https://huggingface.co/datasets/blanchon/OSCD_RGB
- **IEEE DataPort Archive:** https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection
- **License:** Open Access Academic Research (Daudt et al., IGARSS 2018).

### 2.3 DIOR-RSVG (High-Resolution Visual Grounding & Counting)
- **Description:** Benchmark for referring expression localization and object detection in optical satellite scenes, featuring 38,320 grounded queries across 20 discrete categories including airplanes, airports, bridges, harbors, ships, and vehicles.
- **Sensor Modality:** Optical aerial and satellite high-resolution RGB (0.5m – 2.0m spatial resolution).
- **Primary Endpoint:** https://huggingface.co/datasets/pzhang1990/DIOR-RSVG
- **Hugging Face Mirror:** https://huggingface.co/datasets/LittleCollections/DIOR-RSVG
- **License:** Academic Research Benchmark (Zhan et al., IEEE TGRS 2023).

### 2.4 RSICD (Remote Sensing Image Captioning Dataset)
- **Description:** Extensive satellite description corpus containing 10,921 remote sensing scenes and 54,605 human-curated reference descriptions across 30 distinct land-use biomes.
- **Sensor Modality:** Optical RGB imagery (224 x 224 pixels).
- **Primary Endpoint:** https://huggingface.co/datasets/arampacha/rsicd
- **GitHub Repository:** https://github.com/201528014227051/RSICD_optimal
- **License:** Open Academic Research License (Xiao et al., IEEE TGRS 2017).

### 2.5 RSVQA (Remote Sensing Visual Question Answering)
- **Description:** Dedicated question-answering benchmark for Earth observation data, evaluating presence, counting, and area comparison queries grounded on Sentinel-2 optical imagery.
- **Sensor Modality:** Sentinel-2 Low-Resolution (LR) and Aerial High-Resolution (HR).
- **Zenodo Official Record:** https://zenodo.org/records/6344334
- **Hugging Face Mirror (LR-2k):** https://huggingface.co/datasets/dmarsili/RSVQA-LR-2k
- **License:** Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).

---

## 3. Quick Reference for Google Form Submission

- **If the Google Form accepts file uploads (PDF/DOCX):**
  Upload the generated PDF file: `SatQuery_AI_Dataset_Links_and_Documentation.pdf`
- **If the Google Form requires a single text URL for "Dataset Link":**
  Paste the primary multimodal benchmark link:
  `https://huggingface.co/datasets/narendraaironi/bigearthnet-14k`
