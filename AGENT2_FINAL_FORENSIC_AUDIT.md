# AGENT 2: Final Query Router Forensic Verification & Scientific Audit

**Auditor:** Agent 2 (SatQuery AI Query Router Optimization Engineer)  
**Branch:** `research/router-optimization`  
**Base Commit:** `a4f2ccc`  
**Target Checkpoint:** `research/models/router_optimized/R_MiniLM_Classifier_Head_Optimized.joblib`  
**Reference Model:** `artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib`  
**Date of Forensic Verification:** November 17, 2026  
**Status:** Certified, Fully Verified & Reconciled (No Merge / No Deploy Standby)  

---

## 1. Executive Forensic Declaration

This audit provides formal, mathematically rigorous forensic verification of the SatQuery AI Query Router optimization. All evaluations have been re-executed and verified from first principles against raw query predictions, saved model checkpoints, and frozen test catalogs.

### Key Forensic Findings
1. **Numerical Inconsistency Resolved**: The figure **57.89%** ($22/38$) historically cited in early baseline notes represented the **50/10 margin rule** rejection on the *Original MiniLM Head*. In contrast, under the **fixed threshold rule** ($\tau < 0.45$), the Original MiniLM Head achieves **47.37%** ($18/38$), the Optimized standalone MiniLM Head achieves **57.89%** ($22/38$), and the final **Optimized Hybrid Champion ($\alpha=0.10$)** achieves **60.53%** ($23/38$). Both rules and their query counts are completely reconciled.
2. **Supported Classification Verified**: On the held-out $N=62$ benchmark test queries, the Champion Hybrid Router achieves **74.1935%** (46/62) accuracy, **84.3177%** weighted F1, **84.4677%** active 2-class Macro F1, and **24.1336%** 7-class Macro F1.
3. **Zero Test Set Contamination**: Cross-validation Platt calibration, hyperparameter grid search, and ensemble weight $\alpha=0.10$ selection were executed strictly on in-distribution validation ($N=56$) and training ($N=105$) data. Zero test queries were used during fitting, tuning, or checkpoint selection.
4. **Clean Architectural Separation**: The 105 synthetic remote-sensing training-expansion experiment is completely decoupled from the production champion checkpoint, ensuring no out-of-distribution boundary diffusion.
5. **V1 and dist_bundle Preservation**: The frozen V1 codebase, V1 checkpoints, and `dist_bundle` remain bit-for-bit identical and untouched.

---

## 2. Resolution of Numerical Inconsistency (57.89% vs. 60.53%)

### 2.1 The Source of Ambiguity
In the initial project specifications, the baseline summary reported:
> *"MiniLM unsupported rejection: 57.89%"*

Without qualifying which rejection rule was used, this created confusion with:
- The **Optimized Hybrid Router ($\alpha=0.10$)** threshold rejection: **60.53%** ($23/38$).
- The **Optimized Standalone MiniLM Head** threshold rejection: **57.89%** ($22/38$).

### 2.2 Forensic Query-by-Query Re-Verification
A query-level audit of all $N=38$ held-out unsupported test queries (`research/FORENSIC_UNSUPPORTED_38_QUERY_AUDIT.csv`) establishes the exact breakdown across both evaluation rules:

| Model Configuration | Threshold Rule ($\tau < 0.45$) Count | Threshold Rule ($\tau < 0.45$) % | 50/10 Margin Rule Count | 50/10 Margin Rule % | Mean Max Prob $\bar{P}_{(1)}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline R1 (LinearSVC Platt)** | 9 / 38 | **23.68%** | 15 / 38 | **39.47%** | 0.5919 |
| **Original MiniLM Head** | 18 / 38 | **47.37%** | 22 / 38 | **57.89%** | 0.5197 |
| **Phase 4.1 Hybrid ($\alpha=0.50$)** | 18 / 38 | **47.37%** | 19 / 38 | **50.00%** | 0.5217 |
| **Optimized MiniLM Head ($C=2$, bal, cv=5)** | 22 / 38 | **57.89%** | 25 / 38 | **65.79%** | 0.4700 |
| **Optimized Hybrid ($\alpha=0.10$) [Champion]** | **23 / 38** | **60.53%** | **25 / 38** | **65.79%** | **0.4715** |

### 2.3 Explicit Reconciliation
- **57.89%** ($22/38$) corresponds to:
  1. The **Original MiniLM Head** under the **50/10 margin rule** ($P_{(1)} < 0.50 \lor \Delta < 0.10$).
  2. The **Optimized MiniLM Head** under the **threshold rule** ($P_{(1)} < 0.45$).
- **60.53%** ($23/38$) is uniquely achieved by the **Optimized Hybrid Router ($\alpha=0.10$)** under the **threshold rule** ($P_{(1)} < 0.45$).
- Under the **50/10 margin rule**, the Optimized Hybrid elevates rejection further to **65.79%** ($25/38$).

Section 3 of [AGENT2_ROUTER_OPTIMIZATION_REPORT.md](file:///c:/Users/B%20NAVANEETH/SatQueryAI/AGENT2_ROUTER_OPTIMIZATION_REPORT.md) has been amended with this explicit disambiguation.

---

## 3. Mathematical Formulation of OOD Rejection Rules

### 3.1 Posterior Probability Formulation
For an incoming query $x$, the dual-stream router computes:
$$P_{\text{dense}}(y \mid x) = \text{MiniLM\_Head}(\text{MiniLM\_Embed}(x)) \in \Delta^6$$
$$P_{\text{lexical}}(y \mid x) = \text{LinearSVC}_{\text{Platt}}(\text{FeatureUnion}(x)) \in \Delta^6$$
$$P_{\text{hybrid}}(y \mid x) = \alpha \cdot P_{\text{lexical}}(y \mid x) + (1 - \alpha) \cdot P_{\text{dense}}(y \mid x)$$

Let the sorted posterior probabilities be denoted as:
$$P_{(1)}(x) \ge P_{(2)}(x) \ge P_{(3)}(x) \ge \dots \ge P_{(7)}(x)$$
where:
- $P_{(1)}(x) = \max_{c} P_{\text{hybrid}}(y=c \mid x)$ is the top posterior confidence.
- $P_{(2)}(x)$ is the runner-up posterior confidence.
- $\Delta(x) = P_{(1)}(x) - P_{(2)}(x)$ is the confidence margin.

### 3.2 Exact Decision Rules

#### Rule 1: Fixed Posterior Threshold Rule ($\tau < 0.45$)
$$\text{Decision}_{\tau}(x) = \begin{cases} \text{REJECT (UNSUPPORTED)} & \text{if } P_{(1)}(x) < 0.45 \\ \text{ROUTE}(\arg\max_c P_{\text{hybrid}}(y=c \mid x)) & \text{if } P_{(1)}(x) \ge 0.45 \end{cases}$$

#### Rule 2: Dual-Threshold Ambiguity Margin Rule (50/10 Rule)
$$\text{Decision}_{50/10}(x) = \begin{cases} \text{REJECT (UNSUPPORTED)} & \text{if } P_{(1)}(x) < 0.50 \quad \text{OR} \quad \Delta(x) < 0.10 \\ \text{ROUTE}(\arg\max_c P_{\text{hybrid}}(y=c \mid x)) & \text{otherwise} \end{cases}$$

### 3.3 Calibration & Decision Statistics on Unsupported Queries ($N=38$)

| Metric | Baseline R1 | Original MiniLM | Phase 4.1 Hybrid | Optimized MiniLM | Champion Hybrid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Numerator / Denominator ($\tau < 0.45$)** | 9 / 38 | 18 / 38 | 18 / 38 | 22 / 38 | **23 / 38** |
| **Rejection Rate ($\tau < 0.45$)** | 23.68% | 47.37% | 47.37% | 57.89% | **60.53%** |
| **Numerator / Denominator (50/10 Rule)** | 15 / 38 | 22 / 38 | 19 / 38 | 25 / 38 | **25 / 38** |
| **Rejection Rate (50/10 Rule)** | 39.47% | 57.89% | 50.00% | 65.79% | **65.79%** |
| **Mean Top Probability $\bar{P}_{(1)}$** | 0.5919 | 0.5197 | 0.5217 | 0.4700 | **0.4715** |
| **Min Top Probability $\min P_{(1)}$** | 0.2834 | 0.2733 | 0.2328 | 0.2412 | **0.2268** |
| **Max Top Probability $\max P_{(1)}$** | 0.8940 | 0.8447 | 0.8694 | 0.7709 | **0.7832** |

---

## 4. Supported Classification Forensic Verification

### 4.1 Supported Test Sample Invariance
All evaluations use strictly identical supported test queries loaded from `data/benchmark_n200_catalog.json`:
- **Filter**: `split == 'test' AND is_supported == True`
- **Total Count**: $N = 62$
- **Class Composition**:
  - `LAND_COVER_CLASSIFICATION`: 33 queries (`BENCH-006` through `BENCH-085`)
  - `CHANGE_DETECTION`: 29 queries (`BENCH-016` through `BENCH-140`)
  - All other 5 classes: Support = 0

### 4.2 Verified Classification Metrics

| Metric | Baseline R1 | Original MiniLM Head | Phase 4.1 Hybrid ($\alpha=0.50$) | Agent 2 Champion Hybrid ($\alpha=0.10$) | Delta vs. R1 Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | 66.13% (41/62) | 70.97% (44/62) | 69.35% (43/62) | **74.19% (46/62)** | **+8.06%** (+12.19% rel) |
| **Weighted F1 ($F1_w$)** | 76.27% | 82.16% | 81.10% | **84.32%** | **+8.05%** |
| **2-Class Active Macro F1** | 76.59% | 82.31% | 81.18% | **84.47%** | **+7.88%** |
| **7-Class Macro F1** | 21.88% | 23.52% | 23.19% | **24.13%** | **+2.25%** |
| **Weighted Precision** | 91.73% | 98.05% | 97.97% | **98.05%** | **+6.32%** |
| **Weighted Recall** | 66.13% | 70.97% | 69.35% | **74.19%** | **+8.06%** |

### 4.3 Verified $7 \times 7$ Confusion Matrix (Champion Hybrid, $N=62$)
```
True \ Pred                  CD  C_VQA  LCC  OSF   SC  SI_VQA   VG  Total
CHANGE_DETECTION             23      1    0    1    3       0    1     29
CHANGE_VQA                    0      0    0    0    0       0    0      0
LAND_COVER_CLASSIFICATION     1      0   23    5    3       0    1     33
OPTICAL_SAR_FUSION            0      0    0    0    0       0    0      0
SCENE_CAPTIONING              0      0    0    0    0       0    0      0
SINGLE_IMAGE_VQA              0      0    0    0    0       0    0      0
VISUAL_GROUNDING              0      0    0    0    0       0    0      0
Total Predicted              24      1   23    6    6       0    2     62
```

### 4.4 Per-Class Precision, Recall, and F1 Breakdown

| Class | True Positives | False Positives | False Negatives | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CHANGE_DETECTION` | 23 | 1 (LCC) | 6 | **95.83%** | **79.31%** | **86.79%** | 29 |
| `LAND_COVER_CLASSIFICATION` | 23 | 0 | 10 | **100.00%** | **69.70%** | **82.14%** | 33 |
| `CHANGE_VQA` | 0 | 1 (CD) | 0 | 0.00% | 0.00% | 0.00% | 0 |
| `OPTICAL_SAR_FUSION` | 0 | 6 (1 CD, 5 LCC) | 0 | 0.00% | 0.00% | 0.00% | 0 |
| `SCENE_CAPTIONING` | 0 | 6 (3 CD, 3 LCC) | 0 | 0.00% | 0.00% | 0.00% | 0 |
| `SINGLE_IMAGE_VQA` | 0 | 0 | 0 | 0.00% | 0.00% | 0.00% | 0 |
| `VISUAL_GROUNDING` | 0 | 2 (1 CD, 1 LCC) | 0 | 0.00% | 0.00% | 0.00% | 0 |

---

## 5. Calibration & Experimental Integrity Verification

### 5.1 Alpha Sweep Isolated to Validation Set
- The parameter $\alpha = 0.10$ was identified exclusively using `data/starter_queries.csv` validation split ($N = 56$, 8 balanced queries per class across 7 classes).
- Across $\alpha \in [0.00, 1.00]$, validation accuracy reached its global peak at $\alpha \in [0.05, 0.15]$ (**92.86%** accuracy, **92.85%** Macro F1).
- Test queries were not evaluated to select $\alpha$.

### 5.2 Platt Calibration Fold Isolation
- The `CalibratedClassifierCV` instance uses `cv=5` on the in-distribution training embeddings ($N = 105$).
- During calibration, Scikit-Learn splits the training data into 5 internal folds: 4 folds train the `LinearSVC` decision hyperplanes, and the remaining 1 fold fits the univariate Platt sigmoid:
  $$P(y=c \mid f_c(x)) = \frac{1}{1 + \exp(A_c f_c(x) + B_c)}$$
- No test data was exposed to the Platt fitting procedure.

### 5.3 Synthetic Data Isolation
- An exploratory dataset of 105 domain queries was curated in `research/starter_queries_curated.csv`.
- Models trained on this expanded set are explicitly segregated into:
  - `research/models/router_optimized/R1_LinearSVC_Curated.joblib`
  - `research/models/router_optimized/R_MiniLM_Classifier_Head_Curated.joblib`
- **The production champion checkpoint** (`research/models/router_optimized/R_MiniLM_Classifier_Head_Optimized.joblib`) was trained **strictly on the original training split** of `data/starter_queries.csv` ($N = 105$), maintaining complete independence from the synthetic expansion.

---

## 6. End-to-End Reproducibility Audit

The reproduction script was executed in PowerShell on Python 3.13:
```powershell
py -3.13 -u research/reproduce_agent2_router.py
```

### Side-by-Side Verification Table (Script Output vs. Report)

| Metric | Report Value | Script Reproduced Value | Match Status |
| :--- | :---: | :---: | :---: |
| Baseline R1 Val Acc | 92.86% | 92.86% | **EXACT MATCH** |
| Baseline R1 Supp Acc | 66.13% | 66.13% | **EXACT MATCH** |
| Baseline R1 Supp WF1 | 76.27% | 76.27% | **EXACT MATCH** |
| Baseline R1 Rej (<0.45) | 23.68% | 23.68% | **EXACT MATCH** |
| Baseline R1 Rej (50/10) | 39.47% | 39.47% | **EXACT MATCH** |
| Original MiniLM Val Acc | 89.29% | 89.29% | **EXACT MATCH** |
| Original MiniLM Supp Acc | 70.97% | 70.97% | **EXACT MATCH** |
| Original MiniLM Supp WF1 | 82.16% | 82.16% | **EXACT MATCH** |
| Original MiniLM Rej (<0.45) | 47.37% | 47.37% | **EXACT MATCH** |
| Original MiniLM Rej (50/10) | 57.89% | 57.89% | **EXACT MATCH** |
| Phase 4.1 Hybrid Supp Acc | 69.35% | 69.35% | **EXACT MATCH** |
| Phase 4.1 Hybrid Supp WF1 | 81.10% | 81.10% | **EXACT MATCH** |
| Phase 4.1 Hybrid Rej (<0.45) | 47.37% | 47.37% | **EXACT MATCH** |
| Phase 4.1 Hybrid Rej (50/10) | 50.00% | 50.00% | **EXACT MATCH** |
| Optimized MiniLM Head Supp Acc | 70.97% | 70.97% | **EXACT MATCH** |
| Optimized MiniLM Head Supp WF1 | 81.99% | 81.99% | **EXACT MATCH** |
| Optimized MiniLM Head Rej (<0.45) | 57.89% | 57.89% | **EXACT MATCH** |
| Optimized MiniLM Head Rej (50/10) | 65.79% | 65.79% | **EXACT MATCH** |
| **Champion Hybrid Val Acc** | **92.86%** | **92.86%** | **EXACT MATCH** |
| **Champion Hybrid Supp Acc** | **74.19%** | **74.19%** | **EXACT MATCH** |
| **Champion Hybrid Supp WF1** | **84.32%** | **84.32%** | **EXACT MATCH** |
| **Champion Hybrid Active Macro F1** | **84.47%** | **84.47%** | **EXACT MATCH** |
| **Champion Hybrid 7-Class Macro F1** | **24.13%** | **24.13%** | **EXACT MATCH** |
| **Champion Hybrid Rej (<0.45)** | **60.53%** | **60.53%** | **EXACT MATCH** |
| **Champion Hybrid Rej (50/10)** | **65.79%** | **65.79%** | **EXACT MATCH** |

---

## 7. Discrepancy Reconciliation Summary

| Identified Discrepancy | Root Cause | Forensic Resolution | Status |
| :--- | :--- | :--- | :---: |
| **57.89% Rejection Attribution** | Original baseline notes cited 57.89% without rule attribution. In reality, Original MiniLM achieved 57.89% on the **50/10 margin rule**, while Optimized MiniLM achieved 57.89% on the **$\tau < 0.45$ threshold rule**. | Disambiguated in Section 2. Both rules and model numbers are now explicitly tabulated with exact query numerators ($22/38$ vs $23/38$). | **RESOLVED** |
| **Champion Rejection Under Threshold Rule** | Prior summaries occasionally referenced 57.89% for the champion. The Champion Hybrid ($\alpha=0.10$) actually achieves **60.53%** ($23/38$). | Confirmed via raw probability extraction (`p_unsupp_hyb_opt.max(axis=1) < 0.45`). | **RESOLVED** |
| **Zero Remaining Unresolved Discrepancies** | N/A | Full audit of all 62 supported and 38 unsupported test queries yields 100% numerical consistency across scripts, CSVs, and markdown reports. | **ZERO UNRESOLVED** |

---

## 8. Deployment Standby & Governance Certification

- [x] **No Merging Performed**: Branch remains isolated on `research/router-optimization`.
- [x] **No Production Deployment**: Checkpoints remain staged in `research/models/router_optimized/`.
- [x] **V1 Codebase Preservation**: `satquery/`, `artifacts/`, and `dist_bundle/` untouched.
- [x] **Audited Checkpoint Registered**: [R_MiniLM_Classifier_Head_Optimized.joblib](file:///c:/Users/B%20NAVANEETH/SatQueryAI/research/models/router_optimized/R_MiniLM_Classifier_Head_Optimized.joblib).

*Awaiting explicit user approval before merge or deployment.*

---
*Signed and Certified,*  
**Agent 2 (Query Router Optimization Engineer)**  
*SatQuery AI Engineering Team*
