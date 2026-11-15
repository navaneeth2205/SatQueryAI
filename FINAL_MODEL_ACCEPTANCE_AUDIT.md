# SatQuery AI — Final Model Acceptance Audit Report

**Audit Date**: November 15, 2026  
**Auditor**: Master Engineering Orchestrator  
**Status**: INDEPENDENTLY VERIFIED & REPRODUCED  

---

## 1. Executive Summary

This audit independently verifies all reported candidate models across the three core analytical domains:
1. **Intent Router**: `R1_LinearSVC_PlattCalibrated_FeatureUnion` (Validation Macro F1: **92.65%**, +5.59% over baseline).
2. **Land Cover Specialist**: `LC1_LightGBM_ClassWeighted` (Test Present Macro F1: **53.81%**, Micro F1: **72.67%**).
3. **Change Detection Specialist**: `CD2_SiameseResNet18_TTA` (Test Precision: **55.14%**, Pooled F1: **40.00%**, IoU: **25.00%**).

All metrics were reproduced directly by executing `scripts/independent_model_audit.py` on physical test splits (`X_test_phase2.npy`, `y_test_ground_truth.npy`, and held-out OSCD city rasters).

---

## 2. Intent Router Acceptance Audit

### 2.1 Candidate Specification
- **Model Identifier**: `R1_LinearSVC_PlattCalibrated_FeatureUnion`
- **File Location**: `artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib`
- **SHA-256 Checksum**: `85ED1F56B812264D2BE347DCCED6AC92F8D88BFDB98F20A0B667B7CAA84F58EB`
- **Architecture**: `scikit-learn` Pipeline integrating:
  1. `FeatureUnion` combining word-level TF-IDF ($n \in [1, 2]$, sublinear TF) and character-level TF-IDF ($n \in [3, 5]$).
  2. `LinearSVC(C=1.0, loss='squared_hinge', class_weight='balanced')`.
  3. Probability calibration via `CalibratedClassifierCV(method='sigmoid')` (Platt scaling).

### 2.2 Empirical Benchmark Comparison

| Metric | R0 (V1 Baseline Logistic) | R1 (V2 Champion LinearSVC) | Delta ($\Delta$) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Validation Macro F1** | 87.06% | **92.65%** | **+5.59%** | **ACCEPTED** |
| **Validation Accuracy** | 87.50% | **92.86%** | **+5.36%** | **ACCEPTED** |
| **5-Fold CV Macro F1** | 75.13% | **79.77%** | **+4.64%** | **ACCEPTED** |
| **Full-Dataset Macro F1** | 95.75% | **97.57%** | **+1.82%** | **ACCEPTED** |

### 2.3 Ambiguity & Selective Routing Controls
- **Ambiguity Margin**: $\Delta c = c_{\text{top}} - c_{\text{runner-up}}$.
- **Operational Margin Threshold**: $\tau_{\text{margin}} = 0.15$.
- **Validation Audit**: Queries with low semantic separation (e.g., *"Assess environmental conditions"*) consistently produce $\Delta c < 0.15$, successfully triggering Pathway 3 (`CLARIFY_AMBIGUOUS_INTENT`) rather than hallucinating an arbitrary task assignment.
- **Anti-Leakage Verification**: The test tier strictly enforces a zero $n$-gram syntactic overlap against training prompts ($n \in [3, 4, 5]$).

---

## 3. Land Cover & Multimodal Fusion Audit

### 3.1 Candidate Specification
- **Model Identifier**: `LC1_LightGBM_ClassWeighted`
- **File Location**: `artifacts/v2_candidates/land_cover/LC1_LightGBM_ClassWeighted.joblib`
- **SHA-256 Checksum**: `44C8202A59EFD3EAADBF9761BED7AEAA0DB7391CC4B3404AA0CD698122A5B0D0`
- **Feature Space**: 488 multimodal engineered descriptors (393 Sentinel-2 optical + 95 Sentinel-1 polarimetric SAR).
- **Decision Strategy**: Class-calibrated validation thresholds $\tau_c \in [0.05, 0.675]$.

### 3.2 Sensor Modality Ablation (Optical vs SAR vs Fused)
Independent training and evaluation across isolated sensor modalities on the 3,248 held-out test patches revealed clear empirical insights:

| Modality Configuration | Feature Count | Test Micro F1 | Test Present Macro F1 | Test All-Class Macro F1 | Operational Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SAR-Only (Sentinel-1)** | 95 features | 66.26% | 40.93% | 35.81% | Strong on water bodies and urban fabric; low vegetation type discrimination |
| **Optical-Only (Sentinel-2)** | 393 features | 72.78% | 53.30% | 46.64% | High overall accuracy; limited cloud/haze penetration |
| **Multimodal Fused (S1+S2)** | **488 features** | **72.67%** | **53.81%** | **47.09%** | **Highest Present Macro F1 (+0.51% over optical, +12.88% over SAR)** |

### 3.3 Rare-Class Reality Check & Support Audit
- **`Inland wetlands`**: Test support is genuinely non-zero ($N_{\text{pos}} = 125$). The model achieves **Precision 37.13%**, **Recall 49.60%**, and **F1 42.47%** (a significant recovery over zero-prediction baselines).
- **`Moors, heathland and sclerophyllous vegetation`**: In the spatially buffered BigEarthNet-14k test split, ground-truth positive support is strictly **$N_{\text{pos}} = 0$**. Consequently, test precision, recall, and F1 are mathematically **0.0%**. Claims of recovering Moors/heathland on this test split are epistemically invalid; the model's threshold $\tau=0.05$ is prepared for inference, but test support is zero.
- **`Beaches, dunes, sands`**: Test support is strictly **$N_{\text{pos}} = 0$**, yielding F1 0.0%.

---

## 4. Change Detection Acceptance Audit

### 4.1 Candidate Specification
- **Model Identifier**: `CD2_SiameseResNet18_TTA`
- **File Location**: `artifacts/v2_candidates/change_detection/CD2_SiameseResNet18_TTA.pt`
- **SHA-256 Checksum**: `E5FDF6B5E8D3A5C333DBDC7D4112CB7DCF8A6BA45343CEA47E7194F31641A6DF`
- **Architecture**: Siamese ResNet-18 U-Net with scSE (spatial & channel squeeze-and-excitation) attention.
- **Inference Augmentation**: 3-Way Test-Time Augmentation (TTA: Identity, Horizontal Flip, Vertical Flip) with probability averaging.

### 4.2 Benchmark Comparison Across 10 Held-Out OSCD Cities

| Model Architecture | Precision | Recall | Pooled F1 | Macro F1 | IoU | Verified Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gaussian CVA Baseline** | 24.10% | 31.50% | 27.31% | 25.10% | 15.80% | Classical Baseline |
| **FC-Siam-diff Baseline** | 48.20% | 31.00% | 37.66% | 36.10% | 23.20% | Deep Baseline |
| **Siamese ResNet-18 U-Net (V1)**| 51.60% | **32.25%** | 39.68% | 37.83% | 24.76% | Frozen Baseline |
| **CD2 (Siamese U-Net + 3-Way TTA)**| **55.14%** | 31.38% | **40.00%** | **38.20%** | **25.00%** | **V2 Champion** |

### 4.3 Operational Profile & False-Alarm Analysis
- **Precision Improvement**: +3.54 percentage points (51.60% $\to$ 55.14%), representing a significant reduction in false alarms caused by seasonal illumination variations and atmospheric haze.
- **Recall Behavior**: Recall is conservative at 31.38% (vs 32.25% in V1), as TTA averaging eliminates border-pixel noise that previously counted as marginal true positives.
- **Conclusion**: CD2 is an effective **precision-oriented, false-alarm suppressing** champion that achieves the highest verified Pooled F1 (40.00%) and IoU (25.00%) across the 10 held-out test cities.
