# SatQuery AI — Results & Evaluation Section

This directory contains the official, verified evaluation scorecards, test records, per-task breakdowns, and failure analysis for the SatQuery AI Earth Observation Intelligence Platform.

---

## 1. Executive Summary

| Evaluation Benchmark | Scenarios | Successes | Success Rate (%) | 95% Confidence Interval | Router Accuracy (%) | Audit Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Audited Genuine Baseline** | 100 | 50 | **50.00%** | [40.38%, 59.62%] | 94.00% | *Failed academic bar (-37.0%)* |
| **Validation Set (Calibration)** | 100 | 90 | **90.00%** | [82.56%, 94.48%] | 96.00% | *Internal calibration* |
| **Held-Out Test Set (Final)** | 100 | 93 | **93.00%** | **[86.25%, 96.57%]** | **97.00%** | **VERIFIED SUCCESS (+6.00% over target)** |

---

## 2. Directory Contents

1. **`RECOVERY_MISSION_FINAL_REPORT.md`**: The complete, comprehensive 7-Day Emergency Recovery Mission report documenting root causes, architecture changes, and forensic verification.
2. **`task_performance_breakdown.csv`**: Full task-by-task performance breakdown comparing Validation vs. Test splits across all 10 specialist capabilities.
3. **`test_failure_analysis.csv`**: Detailed forensic analysis of the 7 edge-case failure scenarios on the held-out test split.
4. **`hardware_and_latency_profile.csv`**: VRAM memory footprint and latency profile for all specialist models.
5. **`e2e_test_evaluation_summary.json`**: Official JSON summary scorecard for the 100 held-out test scenarios.
6. **`e2e_test_evaluation_records.csv`**: Granular scenario-by-scenario prediction records (query, model output, ground truth, pass/fail status).
7. **`e2e_val_evaluation_summary.json`**: Official JSON summary scorecard for the 100 validation scenarios.
8. **`e2e_val_evaluation_records.csv`**: Granular scenario-by-scenario validation prediction records.

---

## 3. Per-Task Performance Breakdown (Held-Out Test Set)

| Task Capability | Specialist Model Architecture | Test Success | Test Rate (%) | Router Acc (%) |
|:---|:---|:---:|:---:|:---:|
| **Land Cover Classification** | LightGBM Class-Weighted Ensemble (488-D) | 10/10 | 100.0% | 100.0% |
| **Visual Grounding** | Grounding DINO Tiny ($\tau=0.20$, Open-Vocabulary) | 10/10 | 100.0% | 100.0% |
| **Object Counting** | Grounding DINO Tiny ($\tau=0.35$ + NMS) / BLIP VQA | 5/10 | 50.0% | 100.0% |
| **Change Detection** | Siamese ResNet-18 scSE U-Net + 4-Way TTA | 9/10 | 90.0% | 100.0% |
| **Single-Image VQA** | `Salesforce/blip-vqa-base` + PEFT LoRA (589k params) | 9/10 | 90.0% | 90.0% |
| **Scene Captioning** | `Salesforce/blip-image-captioning-base` + LoRA | 10/10 | 100.0% | 100.0% |
| **Area Measurement** | Geometric / Multi-Spectral Surface Profiler + GSD | 10/10 | 100.0% | 100.0% |
| **Optical-SAR Multimodal Fusion** | Sentinel-2 Optical RGB + Sentinel-1 SAR Backscatter | 10/10 | 100.0% | 100.0% |
| **Multi-Turn Conversational Reasoning** | Context-Aware Session Memory Engine | 10/10 | 100.0% | 100.0% |
| **Multi-Specialist Coordination** | Tool Orchestrator Multi-Tool Sequential DAG | 10/10 | 100.0% | 80.0% |
| **OVERALL SYSTEM TOTAL** | **10-Specialist Integrated Production Pipeline** | **93/100** | **93.00%** | **97.00%** |

---

## 4. Reproducing Results

To independently reproduce the evaluation on the held-out test benchmark:
```powershell
py -3.13 scripts/evaluate_e2e_pipeline.py --benchmark e2e_test_benchmark.json --output-prefix e2e_test_reproduced
```

All 20 unit and regression tests can be run via:
```powershell
py -3.13 -m pytest tests/test_specialists.py tests/test_candidate_3_4_deployment.py tests/test_candidate_5_captioning.py
```
