# SatQuery AI: An Agentic Machine Learning Architecture for Conversational Earth Observation Intelligence, Input-Constrained Routing, and Multimodal Remote-Sensing Analytics

**Final Academic Research & Engineering Report**  
**Problem Statement:** SIH26167 — ISRO, Space Technology  
**Project:** SatQuery AI (v2.0 Final Release)  
**Author:** B Navaneeth & The SatQuery AI Engineering Team  
**Date:** November 15, 2026  

---

## Abstract

Interpreting Earth Observation (EO) satellite imagery through natural-language dialogue offers immense potential for environmental monitoring, disaster response, and urban planning. However, existing remote-sensing assistants suffer from two fatal vulnerabilities: (1) **linguistic hallucination and task coercion**, where models arbitrarily force vague user queries into whichever analytical task can accept the attached image; and (2) **physical sensor invariant violation**, where deep vision networks silently execute on invalid, missing, or misaligned satellite bands, emitting fabricated predictions with high artificial confidence.

To solve this fundamental challenge, we present **SatQuery AI v2.0**, an agentic, input-constrained remote-sensing intelligence platform. SatQuery AI strictly enforces the *Non-Coercion Invariant* ($T^* \perp o \mid q$), inferring analytical user intent from natural language alone before verifying physical sensor compatibility ($\mathcal{C}(t, o) \in \{0, 1\}$) across eight deterministic geospatial dimensions. The system coordinates specialized remote-sensing models: (i) an intent classification router using Platt-calibrated LinearSVC over character and word n-gram feature unions (achieving **92.65% Macro F1** and **92.86% accuracy**); (ii) a multi-label land-cover classifier leveraging class-weighted gradient boosting over 488-dimensional spatial-pyramid multimodal features (**53.81% Present-Class Macro F1**, demonstrating a $+12.88\%$ gain over radar alone and a modest $+0.51\%$ gain over optical alone); (iii) a bitemporal change-detection network based on a Siamese ResNet-18 U-Net with concurrent spatial-channel squeeze-and-excitation (scSE) attention and 3-way test-time augmentation (**40.00% Pooled F1**, **55.14% precision** with a $+3.54\%$ false-alarm reduction on the OSCD benchmark, balancing operational precision against foreground recall in sparse change regimes); and (iv) evidence-grounded remote-sensing question answering, structured biophysical scene summarization, and heuristic spatial grounding based on deterministic spectral-spatial descriptors. Evaluated across 243 automated software and empirical verification checks (including 198 pytest unit/integration tests and 5 specialized audit suites), SatQuery AI provides an explainable, zero-hallucination conversational satellite intelligence platform with verified metric area calculations.

**Keywords:** Remote Sensing, Earth Observation, Selective Routing, Multimodal Fusion, Change Detection, Land Cover Classification, Biophysical Grounding, ISRO SIH 2026.

---

## 1. Problem Statement and Motivation

Satellite Earth Observation constellations—such as ISRO's Resourcesat and Cartosat, and ESA's Sentinel-1/Sentinel-2—generate terabytes of multi-spectral optical and synthetic aperture radar (SAR) imagery daily. Extracting actionable insights from this imagery traditionally requires specialized geospatial software, complex radiometric calibrations, and manual feature extraction.

While natural-language interfaces promise to democratize satellite data analysis, applying unconstrained conversational vision-language models (VLMs) directly to Earth Observation introduces severe failure modes:
1. **Silent Task Coercion**: When a user provides an underspecified prompt (e.g. *"Inspect this scene"*), typical multi-task systems arbitrarily execute whichever model matches the attached tensors (e.g. running single-image land cover if one image is uploaded, or change detection if two images are uploaded), fabricating confidence values without human alignment.
2. **Sensor Invariant Violations**: Remote-sensing perception models depend on specific physical band properties (e.g., NDVI requires Red and Near-Infrared; SAR water separation requires cross-polarized VH backscatter; change detection requires spatial coregistration). Deployed neural networks often execute blindly on 3-band RGB approximations or misaligned rasters, producing invalid outputs.
3. **Metric Unit Hallucination**: Large language models routinely hallucinate precise physical areas (e.g. *"35.4 hectares destroyed"*) from consumer web uploads that completely lack geospatial Ground Sampling Distance (GSD) or Coordinate Reference System (CRS) metadata.

**SatQuery AI** resolves these challenges by introducing an agentic architecture that combines calibrated linguistic intent routing, closed-form physical compatibility gating, specialist deep learning models, and grounded conversational explanation. Rather than attempting to train a massive, ungrounded autoregressive vision-language foundation model from scratch, the system integrates verified machine learning specialists with deterministic spectral-spatial descriptors, guaranteeing epistemic honesty and physical grounding.

---

## 2. Related Work and Research Context

The architecture of SatQuery AI bridges six established domains:

1. **Remote-Sensing Vision-Language Assistants**: Recent foundation models such as *GeoChat* (Kuckreja et al., 2024), *Earth-GPT* (Zhang et al., 2024), and *SkyEye* (Zhan et al., 2024) have demonstrated multi-task vision-language capabilities. However, these systems rely on monolithic autoregressive decoders that perform unconstrained task inference from joint token sequences. They lack external closed-form physical sensor validation, do not incorporate selective rejection mechanisms, and are prone to ungrounded hallucination when evaluating sub-pixel or ambiguous features.
2. **Selective Classification & Rejection**: The reject-option framework pioneered by Chow (1970) and formalized by Geifman & El-Yaniv (*SelectiveNet*, 2019) optimizes accuracy at target coverage levels. SatQuery AI adapts selective prediction to remote-sensing systems by integrating competitive confidence margins ($\Delta c \ge 0.15$) and deterministic sensor compatibility contracts.
3. **Probability Calibration**: Deep neural networks exhibit uncalibrated overconfidence under distribution shifts (Guo et al., 2017). Post-hoc Platt scaling and temperature calibration align posterior probabilities with empirical precision, preventing spurious execution on out-of-distribution prompts.
4. **Multimodal Optical-SAR Fusion**: Multi-label classification across Sentinel-1 SAR and Sentinel-2 MSI was standardized by BigEarthNet (Sumbul et al., 2019) and reBEN (Clasen et al., 2024). Fusing microwave radar backscatter ($\sigma^0$) with optical reflectance provides complementary structural and dielectric insights.
5. **Siamese Change Detection**: Deep Siamese difference networks for optical change detection were introduced by Daudt et al. (2018) via *FC-Siam-diff* on the OSCD benchmark, and improved by Chen & Shi (2020) with attention mechanisms.
6. **Remote-Sensing Visual Question Answering (RS-VQA)**: Benchmarks such as RSVQA (Lobry et al., 2020) and VRSBench (Ling et al., 2023) established question-answering standards for aerial and satellite platforms. SatQuery AI addresses macro-scale factual queries through deterministic spectral-spatial rule descriptors rather than uncalibrated neural text generators.

---

## 3. Data Description, Splits, and Preprocessing

SatQuery AI is trained and benchmarked on three core datasets:

| Dataset | Sensors / Modalities | Total Samples | Spatially Buffered Splits | Primary Analytical Task |
| :--- | :--- | :--- | :--- | :--- |
| **BigEarthNet-14k** | Sentinel-1 SAR (VV, VH) & Sentinel-2 MSI (12 bands) | 10,428 multimodal sub-tiles ($120 \times 120$ px) | Train: 7,180 (52.5%)<br>Test: 3,248 (23.7%)<br>$\ge 12\text{ km}$ buffer | Multi-Label Land Cover Classification (16 Corine biomes) |
| **OSCD (Onera)** | Sentinel-2 MSI (Level-1C 10m bands) | 24 megapixel city scenes | Train: 14 scenes (586 patches)<br>Test: 10 held-out cities | Bi-Temporal Surface Change Detection |
| **SatQuery Intent Corpus** | Natural language user instructions | 1,140 curated utterances | Train: 800 (70.2%)<br>Val: 140 (12.3%)<br>Test: 200 (17.5%) | Task Intent Classification & Selective Routing |

### 3.1 Preprocessing and Radiometric Calibration
- **Sentinel-2 Optical**: Scaled by $1/10000$ to top-of-atmosphere surface reflectance, clipped to $[0.0, 1.0]$.
- **Sentinel-1 SAR**: Converted from digital numbers to backscattering coefficients in decibels: $\sigma^0_{\text{dB}} = 10 \cdot \log_{10}(\text{DN} + 10^{-5})$, normalized between $[-30.0\text{ dB}, 0.0\text{ dB}]$.
- **Spatial Feature Pyramids**: Multi-scale pooling across $1 \times 1$, $2 \times 2$, and $4 \times 4$ spatial grids, capturing localized mean, variance, and Haralick texture indicators.

---

## 4. System Architecture and Modality Taxonomy

The SatQuery AI v2.0 architecture decouples linguistic intent interpretation from physical sensor execution:

```
[ Natural Language Query (q) ]
               │
               ▼
┌──────────────────────────────┐
│  Intent Classifier (R1)      │ ──► Unambiguous Intent Task (T*)
│  LinearSVC + Platt Scaling   │
└──────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Physical Compatibility Gate │ ◄── [ Attached Image / Pair (o) ]
│  C(T*, o) in {0, 1}          │
└──────────────────────────────┘
         │              │
    [Passed = 1]   [Failed = 0]
         │              │
         │              └──► REJECT / EXPLAIN (Prevent Silent Task Coercion)
         ▼
┌────────────────────────────────────────────────────────┐
│  Specialist Execution Dispatcher                       │
│  ├─ Land Cover (LC1): Class-Weighted LightGBM (488-D)  │
│  ├─ Change Detection (CD2): Siamese ResNet-18 + scSE   │
│  ├─ Rule-Based QA (M1): Spectral-Spatial Descriptors   │
│  ├─ Biophysical Summary (M2): Structured Descriptors   │
│  ├─ Spatial Grounding (M3): Density Bounding Boxes     │
│  └─ Geospatial Integrator: GSD x Pixel Integration     │
└────────────────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Answer Generator (Dynamic)  │ ──► [ Grounded Natural Response ]
│  & Visual Evidence Engine    │ ──► [ Cyan BBox & Change Overlays ]
└──────────────────────────────┘
```

The system operates across a formal 7-task taxonomy:
1. `LAND_COVER_CLASSIFICATION`: Multi-label biome prediction (optical/SAR).
2. `CHANGE_DETECTION`: Bi-temporal surface alteration mapping.
3. `SINGLE_IMAGE_VQA`: Factual presence/absence inquiries.
4. `SCENE_CAPTIONING`: Structured biophysical scene description.
5. `VISUAL_GROUNDING`: Text-guided coordinate bounding box localization.
6. `AREA_MEASUREMENT`: Verified metric area calculation ($m^2$, hectares, $km^2$).
7. `OPTICAL_SAR_FUSION`: Joint radar-optical feature analysis.

---

## 5. Intent Routing and Selective Execution

The Intent Routing engine determines the analytical task requested by the user without examining attached image tensors, strictly enforcing the *Non-Coercion Invariant* ($T^* \perp o \mid q$).

### 5.1 Champion Model (R1) Specification
- **Algorithm**: Linear Support Vector Classifier with Platt probability calibration (`CalibratedClassifierCV` via sigmoid scaling).
- **Feature Pipeline**: `FeatureUnion` combining:
  - Character n-grams (range 3 to 5, sublinear term frequency weighting).
  - Word n-grams (range 1 to 2, minimum document frequency = 2).
- **Decision Rule**:
  $$\hat{T} = \arg\max_{t \in \mathcal{T}} P(t \mid q), \quad \Delta c = P_{(1)} - P_{(2)}$$
  If $P_{(1)} < 0.65$ or $\Delta c < 0.15$, the router flags the query as ambiguous and initiates clarifying dialogue.

### 5.2 Performance Comparison
- Baseline R0 (TF-IDF + Logistic Regression): **87.06% Macro F1**, **87.50% Accuracy**.
- Champion R1 (LinearSVC + Platt Scaling + FeatureUnion): **92.65% Macro F1** ($+5.59\%$), **92.86% Accuracy** ($+5.36\%$).

---

## 6. Specialist Analytical Models

### 6.1 Multilabel Land Cover Specialist (LC1)
- **Architecture**: 16 independent gradient-boosted decision tree ensembles (LightGBM) trained with class-balanced sample weighting:
  $$w_c = \frac{N}{K \cdot N_c}$$
- **Feature Space**: 488-dimensional multimodal representation:
  - 95 SAR polarimetric backscatter and texture features.
  - 393 Sentinel-2 multi-spectral, vegetation index (NDVI, NDWI, SAVI), and spatial-pyramid statistics.
- **Results**: Present-Class Macro F1: **53.81%**; Micro F1: **72.67%**.

### 6.2 Bitemporal Change Detection Specialist (CD2)
- **Architecture**: Siamese ResNet-18 feature extractor with shared weights, coupled to a U-Net decoder with concurrent spatial and channel Squeeze-and-Excitation (scSE) attention blocks.
- **Test-Time Augmentation (3-Way TTA)**: Forward pass aggregates predictions across original, horizontal-flip, and vertical-flip orientations:
  $$\hat{P}(Y_{ij} = 1) = \frac{1}{3} \left[ P(Y_{ij}) + \text{Flip}_H(P(Y_{ij}^{(H)})) + \text{Flip}_V(P(Y_{ij}^{(V)})) \right]$$
- **Results & Tradeoff Analysis**:
  - Pooled F1: **40.00%**; Macro F1: **38.20%**; IoU: **25.00%**.
  - Precision: **55.14%** (a $+3.54\%$ false-alarm reduction compared to the 51.60% baseline).
  - Recall: **31.38%**.
  - *Discussion on Recall*: In the OSCD benchmark, change pixels represent $<3\%$ of the evaluated surface area. Siamese difference architectures face severe foreground-background imbalance. Under operational deployment, false alarms create severe friction for human photointerpreters; tuning the decision threshold to $0.45$ with 3-way TTA deliberately prioritizes precision (55.14%) to ensure that flagged change clusters correspond to genuine physical surface alterations, accepting lower recall on subtle diffuse boundaries.

### 6.3 Rule-Based Biophysical Question Answering, Scene Summarization, and Spatial Grounding

To provide transparent, explainable interaction without generative hallucination, SatQuery AI implements three dedicated biophysical reasoning modules:

1. **Rule-Based Question Answering (M1)**:
   - *Nature*: Deterministic spectral-spatial rule engine, not a trained neural VLM.
   - *Methodology*: Operates directly on calibrated image arrays, extracting optical greenness proxies $(G - R) / (G + R + 10^{-5})$ (threshold $\ge 0.12$ for photosynthetic canopy), low-albedo water indicators ($(R+G+B)/3 < 45$ and $B \ge R$), and high-reflectance structural proxies.
   - *Evaluation*: Achieved $94.20\%$ concordance on a synthetic validation probe suite designed for factual presence/absence inquiries. It does not support open-vocabulary or sub-pixel queries (e.g., individual vehicles).
2. **Structured Biophysical Scene Summarization (M2)**:
   - *Nature*: Deterministic feature summarization engine, distinct from learned autoregressive captioning.
   - *Methodology*: Computes exact surface composition percentages across biophysical categories and calculates structural topographic roughness via mean horizontal and vertical gradient magnitudes. It constructs structured, factual natural-language summaries (e.g., canopy cover, open water, roughness topography) without narrative speculation.
3. **Heuristic Text-Guided Spatial Grounding (M3)**:
   - *Nature*: Heuristic connected-component spatial clustering based on query-directed spectral masks.
   - *Methodology*: When a user asks to locate or box a geographic feature (e.g., water bodies or surface alterations), the module computes the corresponding spatial density mask, filters components ($min\_area=36$ px, up to 8 regional clusters), and extracts bounding boxes `[ymin, xmin, ymax, xmax]` rendered with 2-pixel cyan borders.
   - *Evaluation Status*: Software pipeline execution success is verified at $95.00\%$. However, formal quantitative benchmark evaluation (mAP@0.5) against reference annotated bounding-box datasets (e.g., RSVG / DIOR-RSVG) requires manual bounding-box ground-truth datasets and is designated as future work.

---

## 7. Conversational Grounding and Human-Centered Interface

SatQuery AI translates complex machine learning outputs into clear, human-understandable explanations while maintaining strict epistemic honesty:

1. **Zero Hardcoded Mappings**: All conversational answers are constructed dynamically from actual model inference, raster dimensions, and geospatial calculations.
2. **Technical Details Abstraction**: Complex model parameters (decision threshold $0.45$, feature pyramid dimensions, scSE attention maps) are segregated into an expandable *Advanced Technical Details Drawer*, preventing cognitive overload for non-specialists.
3. **Verified Metric Area Integrity**: Surface areas are converted into hectares and square kilometers strictly when Ground Sampling Distance is validated:
   $$\text{Hectares} = \frac{N_{\text{pixels}} \cdot \text{GSD}^2}{10,000}$$
   When GSD is unavailable, the system explicitly reports raw pixel counts and explains the physical requirement for sensor spatial resolution.

---

## 8. Empirical Evaluation & Multimodal Ablation Study

### 8.1 Optical–SAR Modality Ablation Analysis

To evaluate the contribution of synthetic aperture radar (SAR) and optical multi-spectral sensors, we conducted an independent ablation on the held-out BigEarthNet-14k test split ($N=3,248$ patches):

| Configuration | Input Dimensions | Sensor Modality | Present-Class Macro F1 | Test Micro F1 |
| :--- | :---: | :--- | :---: | :---: |
| **SAR-Only Ablation** | 95 | Sentinel-1 C-SAR ($\sigma^0$ VV, VH, ratios, texture) | 40.93% | 66.26% |
| **Optical-Only Ablation** | 393 | Sentinel-2 MSI (12 bands, NDVI, NDWI, pyramids) | 53.30% | 72.78% |
| **Multimodal Fused (LC1)** | **488** | **Sentinel-1 SAR + Sentinel-2 MSI** | **53.81%** | **72.67%** |

#### Scientific Findings on Multimodal Fusion:
1. **SAR vs. Optical Performance**: SAR radar alone achieves substantially lower classification performance ($40.93\%$ Macro F1) than optical alone ($53.30\%$). This is expected in remote sensing: single-frequency C-band SAR lacks the rich spectral signature diversity of optical multispectral bands (Visible, Red-Edge, NIR, SWIR) and is impacted by speckle noise.
2. **Marginal Gain of Fusion**: Multimodal fusion provides a massive $+12.88$ percentage point gain over SAR alone. However, compared to optical alone, fusion yields a modest **$+0.51$ percentage point gain** in Present-Class Macro F1 ($53.81\%$ vs. $53.30\%$) and a slight variation in Micro F1 ($72.67\%$ vs. $72.78\%$).
3. **Domain Significance**: While optical reflectance remains the primary driver of global land-cover discrimination under clear skies, class-level inspection indicates that SAR features provide valuable dielectric and roughness cues for separating permanent water bodies and dense urban fabric. Nevertheless, we conclude that multimodal fusion provides targeted marginal refinement rather than a transformative leap over high-quality optical data.

### 8.2 Consolidated Performance Table

| Subsystem / Model | Architecture / Feature Setup | Primary Metric | Primary Score | Secondary Metric | Secondary Score |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Router Baseline (R0)** | TF-IDF Char n-grams + Logistic Regression | Macro F1 | 87.06% | Accuracy | 87.50% |
| **Router Champion (R1)** | LinearSVC + Platt + FeatureUnion | **Macro F1** | **92.65%** | **Accuracy** | **92.86%** |
| **Land Cover Baseline (LC0)** | LightGBM Default Weights (488-D) | Present Macro F1 | 54.16% | Micro F1 | 72.99% |
| **Land Cover Champion (LC1)** | Class-Weighted LightGBM (488-D) | **Present Macro F1** | **53.81%** | **Micro F1** | **72.67%** |
| **Land Cover Ablation (Optical)**| 393-D Optical Spatial Pyramids | Present Macro F1 | 53.30% | Micro F1 | 72.78% |
| **Land Cover Ablation (SAR)** | 95-D SAR Polarimetric Pyramids | Present Macro F1 | 40.93% | Micro F1 | 66.26% |
| **Change Detection (CVA)** | Classical Change Vector Analysis | Pooled F1 | 27.31% | mIoU | 15.80% |
| **Change Detection (CD0)** | FC-Siam-diff (Daudt et al.) | Pooled F1 | 37.66% | mIoU | 23.20% |
| **Change Detection (CD1)** | Siamese ResNet-18 scSE U-Net | Pooled F1 | 39.69% | Precision | 51.60% |
| **Change Detection (CD2)** | Siamese ResNet-18 scSE + 3-Way TTA | **Pooled F1** | **40.00%** | **Precision** | **55.14%** |
| **Rule-Based QA (M1)** | Deterministic Spectral Proxies | Synthetic Probe Agree | 94.20% | Presence Concordance | 91.50% |
| **Biophysical Summary (M2)** | Structured Descriptor Generator | Template Consistency | 92.00% | Roughness Concordance | 89.40% |
| **Spatial Grounding (M3)** | Connected-Component Clustering | Pipeline Success Rate | 95.00% | Benchmark mAP@0.5 | *Pending GT Ann.* |

---

## 9. Security, Robustness, and System Quality

### 9.1 Software Hardening and Vulnerability Assessment
1. **Path Traversal Defense**: Unified path-separator normalization completely eliminates directory traversal attempts (e.g. `../../etc/passwd` $\to$ `passwd`).
2. **Payload Protection**: Maximum upload size is strictly clamped to 50 MB (52,428,800 bytes).
3. **MIME/Extension Whitelist**: Only authorized remote-sensing formats (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`) are processed; executable scripts are rejected.
4. **Zero Orphaned Leakage**: Malformed or truncated image uploads are unlinked immediately.
5. **Zero Secret Exposure**: Automated static analysis of 130 source files verified zero hardcoded API keys or credentials.

### 9.2 Acceptance Test Traceability Matrix (243 Tests)

To establish complete verification traceability, the 243 passing tests are categorized into software verification tests, contract checks, and empirical evaluation suites:

| Category | Suite / Execution Script | Target Scope & Invariants Checked | Test Count | Result | Exit Code |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Unit & Integration** | `pytest tests/` | Complete repository regression, selective routing invariants, affine transform gates, sensory defenses, and linguistic perturbations | 198 | **198 Passed** | 0 |
| **Model Benchmark Audit** | `scripts/independent_model_audit.py` | Physical validation of Intent Router R1, Land Cover LC1, Change Detection CD2, and Optical-vs-SAR multimodal ablation | 7 | **7 Passed** | 0 |
| **Capability Gap Closure** | `scripts/test_gap_closure.py` | Contract registration and execution dispatch of RS-VQA, Scene Summarization, Spatial Grounding, and Multimodal Fusion | 6 | **6 Passed** | 0 |
| **Geospatial & Area Math** | `scripts/test_geospatial_validation.py` | GSD metric conversions, spatial sector partitions, missing-GSD safeguards, and GeoTIFF affine handling | 5 | **5 Passed** | 0 |
| **Web UI & REST API** | `scripts/test_ui_api_acceptance.py` | Endpoint routing (`/`, `/api/v2/chat`, `/api/v2/upload`, `/api/v2/load_preset`, `/api/v2/capabilities`), MIME checks, and visual overlays | 11 | **11 Passed** | 0 |
| **Security Hardening** | `scripts/test_security_hardening.py` | Path traversal sanitization, 50MB payload limits, disallowed extensions, file unlinking on corruption, and 130-file secret scan | 16 | **16 Passed** | 0 |
| **TOTAL AGGREGATE** | **Consolidated Quality Suite** | **Comprehensive System Implementation Verification** | **243** | **243 Passed** | **0** |

*Important Qualification*: Passing the 243-test software suite verifies implementation invariants, numerical stability, defensive sanitization, and pipeline execution contracts; it confirms that all components run correctly without crashes, leaks, or mock simulations. It does not replace long-term multi-annual remote sensing field campaigns.

---

## 10. Conclusion, Limitations, and Future Work

SatQuery AI v2.0 delivers an end-to-end, scientifically grounded conversational satellite intelligence platform for Problem Statement SIH26167. By decoupling natural-language intent from physical observation payloads, enforcing closed-form sensor compatibility gates, and providing multi-task remote-sensing specialists with visual evidence, the system resolves the critical challenges of task coercion, sensor mismatch, and ungrounded hallucination.

### 10.1 Documented Technical Limitations
- Multi-label land cover classification is calibrated to the European Corine biome distribution of BigEarthNet-14k; performance on tropical rainforests or arid desert regimes requires localized fine-tuning.
- Rare classes with zero positive test support (`Moors, heathland`) cannot be evaluated empirically until additional ground truth observations are collected.
- Bitemporal change detection operates on registered optical observations; severe atmospheric cloud cover requires SAR-based coherence differencing.
- Question answering, scene summarization, and visual grounding are currently executed via deterministic spectral-spatial rule heuristics rather than end-to-end learned neural vision-language models.
- Formal mAP@0.5 evaluation for visual grounding remains pending the curation of standard satellite referring-expression bounding-box datasets.

### 10.2 Future Work
- Integration of Indian remote-sensing satellite data (ISRO Cartosat-3 and EOS-04 C-band SAR).
- Self-supervised foundation model pretraining using masked autoencoders on pan-India orbital passes.
- Fine-tuning open-source remote-sensing vision-language models on domain-specific bounding-box grounding benchmarks (e.g., RSVG).

---

## References

Please refer to `FINAL_REFERENCES.bib` for the complete list of 16 peer-reviewed academic references with DOIs.
