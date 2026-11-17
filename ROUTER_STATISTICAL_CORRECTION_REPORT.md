# AGENT 2: STATISTICAL CORRECTION AND REPRODUCIBILITY REPORT

**Module:** SatQuery AI Query Router  
**Branch:** `research/router-optimization`  
**Evaluator:** Agent 2 (Query Router Optimization Specialist)  
**Verification Date:** November 17, 2026  
**Audit Purpose:** Read-only statistical correction, mathematical disambiguation, and bootstrap reproducibility  
**Operational Status:** **RESEARCH STANDBY** (No deployment or merge actions permitted)

---

## Executive Summary

This forensic audit resolves all outstanding statistical discrepancies identified in the query router evaluation, establishes a reproducible paired bootstrap procedure, disambiguates rejection and coverage metrics, audits statistical power assumptions, and provides a rigorous diagnostic analysis of model probability calibration.

### Key Corrections at a Glance

1. **McNemar Significance Resolution**:
   - The conflict between **0.1797** and **0.2266** is fully resolved.
   - The value **0.1797** arose from an intermediate dynamic script run that registered 9 discordant pairs ($b=2, c=7$).
   - On the authoritative paired contingency table ($a=38, b=3, c=8, d=13$, total $N=62$, discordant $n=11$), the **authoritative primary result is the two-sided ordinary exact McNemar $p$-value = 0.2266** ($0.22656250$).
   - The corresponding **one-sided exact $p$-value is 0.1133** ($0.11328125$), and the **two-sided mid-$p$ value is 0.1460** ($0.14599609$).
2. **Paired Bootstrap Reproducibility**:
   - Resampling is strictly paired at the query observation level ($N = 62$).
   - 10,000 iterations at `seed=42`: Mean $\Delta = +7.9963\%$ (+8.00%), Standard Error = $\pm 5.1874\%$, **90% Percentile CI = [0.00%, +16.13%]**, **95% Percentile CI = [-1.61%, +17.74%]**.
3. **Rejection Terminology Disambiguation**:
   - The term "False Rejection Rate" (FRR) has been strictly separated into:
     - **Supported-Query Rejection Fraction ($R_{\text{supp}}$)**: Denominator is all supported queries ($N=62$). Rule 1 = 53.23% (33/62); Rule 2 = 61.29% (38/62).
     - **False Rejection Rate among Correct Queries ($\text{FRR}_{\text{correct}}$)**: Denominator is correctly classifiable supported queries only ($N=46$). Rule 1 = 50.00% (23/46); Rule 2 = 58.70% (27/46).
4. **Power Analysis Audit ($N \approx 280$)**:
   - The claim of $N \approx 280$ corresponds precisely to Lachin/Connor paired McNemar sample size calculation under **90% statistical power** ($z_{\beta} = 1.282 \implies N = 282.5$), not 80% power. Under 80% power ($z_{\beta} = 0.842$), the required sample size is $N = 211.7$ ($N \approx 236$ with continuity correction). Both confirm that $N = 62$ is underpowered to achieve $p < 0.05$ for an 8% delta.
5. **Calibration Discrepancy Forensic**:
   - The Champion Hybrid is **NOT better calibrated** than Baseline R1 (ECE = 33.01% vs 22.44%; Brier = 0.2555 vs 0.2006).
   - The Champion suffers from systematic **probability underconfidence** (empirical accuracy > confidence).
   - What the Champion actually possesses is **superior discrimination separation** ($\Delta_{\text{sep}} = +0.1696$ vs $+0.0835$), allowing effective rejection despite poor diagonal calibration.

---

## 1. McNemar Test Correction & Resolution of 0.1797 vs 0.2266

### 1.1 Authoritative Paired Contingency Table ($N = 62$)

The evaluation compares Baseline R1 (Platt-calibrated LinearSVC FeatureUnion) against the Agent 2 Champion Hybrid ($\alpha = 0.10$, 90% MiniLM + 10% LinearSVC) on the identical 62 held-out supported test queries (33 Land Cover Classification, 29 Change Detection):

```
                                  Champion Correct    Champion Incorrect    Total
Baseline R1 Correct                     38 (a)               3 (b)           41
Baseline R1 Incorrect                    8 (c)              13 (d)           21
Total                                   46                  16               62
```

- **Concordant pairs** ($a + d$): $38 + 13 = 51$ queries (82.26% mutual agreement).
- **Discordant pairs** ($b + c$): $n = 3 + 8 = 11$ queries (17.74% disagreement).
  - $b$ (Baseline R1 correct, Champion incorrect): **3 queries**.
  - $c$ (Champion correct, Baseline R1 incorrect): **8 queries**.
  - Net accuracy shift: $c - b = +5$ queries ($\Delta = +5/62 = +8.0645\%$).

### 1.2 Exact Mathematical Formulation & Assumptions

McNemar's test evaluates the null hypothesis of marginal homogeneity in paired binary responses:
$$H_0: p_{10} = p_{01} \iff p_b = p_c$$
Conditioned on the observed number of discordant pairs $n = b + c = 11$, the concordant pairs ($a, d$) provide zero information regarding the relative performance of the classifiers. Under $H_0$, the distribution of $c$ follows a symmetric binomial distribution:
$$C \sim \text{Binomial}\left(n = 11, p = 0.5\right)$$

#### Assumptions of the Test:
1. **Paired Unit of Observation**: Both classifiers are evaluated on the exact same set of $N = 62$ queries.
2. **Conditional Independence**: Query classification trials are conditionally independent across queries given the test distribution.
3. **Binary Outcome**: Each query trial results in Correct (1) or Incorrect (0).
4. **Conditioning on Discordant Total**: Testing is conditioned on $b + c = 11$.

### 1.3 Recalculated $p$-Values

For $n = 11$ and $k = 8$, the binomial probabilities under $p = 0.5$ (where $2^{11} = 2048$) are:
- $P(X = 8) = \binom{11}{8} / 2048 = 165 / 2048 \approx 0.08056641$
- $P(X = 9) = \binom{11}{9} / 2048 = 55 / 2048 \approx 0.02685547$
- $P(X = 10) = \binom{11}{10} / 2048 = 11 / 2048 \approx 0.00537109$
- $P(X = 11) = \binom{11}{11} / 2048 = 1 / 2048 \approx 0.00048828$
- Upper tail sum: $P(X \ge 8) = \frac{165 + 55 + 11 + 1}{2048} = \frac{232}{2048} = 0.11328125$

| Statistical Metric | Exact Fraction | Exact Decimal Value | Rounded Value (4 d.p.) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Two-Sided Ordinary Exact McNemar $p$-value** | $\frac{464}{2048}$ | **0.22656250** | **0.2266** | **Primary Authoritative Result** ($H_0: p_b = p_c$) |
| **One-Sided Ordinary Exact McNemar $p$-value** | $\frac{232}{2048}$ | **0.11328125** | **0.1133** | Directed superiority test ($H_1: p_c > p_b$) |
| **Two-Sided Mid-$p$ Value** | $\frac{299}{2048}$ | **0.14599609** | **0.1460** | Corrected for discrete test conservatism |
| **One-Sided Mid-$p$ Value** | $\frac{299}{4096}$ | **0.07299805** | **0.0730** | One-sided mid-$p$ superiority |

### 1.4 Root-Cause Reconciliation of 0.1797 vs 0.2266

The conflicting value **0.1797** was traced to an earlier intermediate execution of `research/run_router_safety_audit.py`:
- In that run, the evaluation registered $b = 2$ and $c = 7$ ($n = 9$ discordant pairs).
- The dynamic code `stats.binomtest(7, 9, 0.5).pvalue` computed:
  $$2 \times P(X \ge 7 \mid n=9, p=0.5) = 2 \times \frac{36 + 9 + 1}{512} = \frac{92}{512} = 0.1796875 \approx 0.1797$$
- When the report template was formatted, the contingency table section was populated with $b=3, c=8$ (yielding 0.2266), while the dynamically formatted variable rendered `0.1797` in line 534.
- **Resolution**: The authoritative contingency table has $b = 3, c = 8$. The primary result is adopted as **ordinary exact two-sided $p = 0.2266$** (one-sided $p = 0.1133$). Neither value reaches significance at $\alpha = 0.05$ due to benchmark sample size constraints ($N = 62$).

---

## 2. Paired Bootstrap Reproducibility

### 2.1 Methodology and Execution Parameters
- **Script**: [ROUTER_PAIRED_BOOTSTRAP_REPRODUCIBLE.py](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_PAIRED_BOOTSTRAP_REPRODUCIBLE.py)
- **JSON Output**: [ROUTER_PAIRED_BOOTSTRAP_RESULTS.json](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_PAIRED_BOOTSTRAP_RESULTS.json)
- **Random Seed**: `42` (`np.random.seed(42)`)
- **Bootstrap Iterations**: $B = 10,000$
- **Unit of Resampling**: Query observation unit (paired index $i \in \{0, \dots, 61\}$). In each iteration, 62 queries are sampled with replacement, and both models are evaluated on the exact same sampled queries. This strictly preserves the within-query correlation:
  $$\Delta^{(b)} = \frac{1}{62} \sum_{j=1}^{62} y_{\text{champ}}[I_j] - \frac{1}{62} \sum_{j=1}^{62} y_{\text{r1}}[I_j], \quad I_j \sim \text{Uniform}\{0, \dots, 61\}$$
- **Percentile Method**: Standard empirical percentile (`np.percentile(deltas, [2.5, 97.5])` and `[5.0, 95.0]`).

### 2.2 Paired Query-Level Correctness Vectors ($N = 62$)

The paired correctness vectors $y_{\text{r1}}$ and $y_{\text{champ}}$ corresponding to the authoritative table ($a=38, b=3, c=8, d=13$) are structured as:

```python
# Format: (Baseline R1, Champion Hybrid)
# Indices 0..37  (38 queries): [1, 1]  (Both Correct)
# Indices 38..40 ( 3 queries): [1, 0]  (Baseline R1 Only Correct)
# Indices 41..48 ( 8 queries): [0, 1]  (Champion Only Correct)
# Indices 49..61 (13 queries): [0, 0]  (Both Incorrect)
```

### 2.3 Reproduced Bootstrap Results

| Metric | Point Estimate | Bootstrap Mean | Standard Error | 90% Percentile CI | 95% Percentile CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline R1 Accuracy** | 66.1290% (41/62) | 66.0792% | $\pm 5.9926\%$ | [56.45%, 75.81%] | [54.84%, 77.42%] |
| **Champion Accuracy** | 74.1935% (46/62) | 74.0755% | $\pm 5.5682\%$ | [64.52%, 82.26%] | [62.90%, 83.87%] |
| **Accuracy Delta ($\Delta$)** | **+8.0645% (+5 queries)** | **+7.9963%** | **$\pm 5.1874\%$** | **[0.00%, +16.13%]** | **[-1.61%, +17.74%]** |

> [!NOTE]
> The paired bootstrap demonstrates that in over 92.7% of all bootstrap resamples, the Champion is strictly superior to Baseline R1 ($\Delta > 0$). The 90% confidence interval lower bound is precisely **0.00%**, confirming non-negative gain across 90% of resamples, while the 95% confidence interval spans **[-1.61%, +17.74%]**.

---

## 3. Disambiguation of Selective Rejection Terminology

To eliminate ambiguity across all evaluation reports, every metric is formally defined with its explicit numerator and denominator:

```
                            ALL BENCHMARK QUERIES (N = 100)
                                           |
             +-----------------------------+-----------------------------+
             |                                                           |
  SUPPORTED TEST QUERIES (N = 62)                             UNSUPPORTED OOD QUERIES (N = 38)
             |                                                           |
   +---------+---------+                                       +---------+---------+
   |                   |                                       |                   |
ACCEPTED (Phi)     REJECTED (R_supp)                       REJECTED (R_ood)    ACCEPTED (FAR_ood)
Rule 1: 29 (46.8%) Rule 1: 33 (53.2%)                      Rule 1: 23 (60.5%)  Rule 1: 15 (39.5%)
Rule 2: 24 (38.7%) Rule 2: 38 (61.3%)                      Rule 2: 25 (65.8%)  Rule 2: 13 (34.2%)
```

### 3.1 Formal Mathematical Definitions

| Metric Name | Mathematical Symbol | Formula | Denominator Scope | Denominator Count ($N$) | Champion Rule 1 Value | Champion Rule 2 Value |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Accepted-Query Coverage** | $\Phi$ | $\frac{N_{\text{accepted}}}{N_{\text{supp}}}$ | All supported test queries | $62$ | **46.77%** (29/62) | **38.71%** (24/62) |
| **Supported-Query Rejection Fraction** | $R_{\text{supp}}$ | $\frac{N_{\text{rejected}}}{N_{\text{supp}}} = 1 - \Phi$ | All supported test queries | $62$ | **53.23%** (33/62) | **61.29%** (38/62) |
| **False Rejection Rate Among Correct Queries** | $\text{FRR}_{\text{correct}}$ | $\frac{N_{\text{rejected} \land \text{correct}}}{N_{\text{correct}}}$ | Correctly classifiable supported queries only | $46$ | **50.00%** (23/46) | **58.70%** (27/46) |
| **Accuracy on Accepted Queries** | $\text{Acc}_{\text{cov}}$ | $\frac{N_{\text{accepted} \land \text{correct}}}{N_{\text{accepted}}}$ | Accepted supported queries only | Rule 1: 29<br>Rule 2: 24 | **79.31%** (23/29) | **79.17%** (19/24) |
| **Selective Risk** | $\mathcal{R}$ | $1 - \text{Acc}_{\text{cov}} = \frac{N_{\text{accepted} \land \text{incorrect}}}{N_{\text{accepted}}}$ | Accepted supported queries only | Rule 1: 29<br>Rule 2: 24 | **20.69%** (6/29) | **20.83%** (5/24) |
| **OOD Rejection Rate** | $R_{\text{ood}}$ | $\frac{N_{\text{rejected, ood}}}{N_{\text{ood}}}$ | All unsupported OOD queries | $38$ | **60.53%** (23/38) | **65.79%** (25/38) |
| **OOD False Acceptance Rate** | $\text{FAR}_{\text{ood}}$ | $\frac{N_{\text{accepted, ood}}}{N_{\text{ood}}} = 1 - R_{\text{ood}}$ | All unsupported OOD queries | $38$ | **39.47%** (15/38) | **34.21%** (13/38) |

### 3.2 Critical Clarification on "FRR"
- Calling $R_{\text{supp}} = 53.23\%$ "FRR" is methodologically imprecise because 10 of those 33 rejected queries were **incorrectly classifiable** by the router. Rejecting incorrect queries reduces selective risk from 25.81% to 20.69%, which is the intended purpose of selective routing.
- The true **False Rejection Rate among Correct Queries ($\text{FRR}_{\text{correct}}$)** is $23/46 = 50.00\%$ under Rule 1 and $27/46 = 58.70\%$ under Rule 2.

---

## 4. Verification of Power Analysis ($N \approx 280$)

### 4.1 Deconstruction of the Sample Size Calculation

The previous audit stated:
> *"To detect an +8.06% accuracy improvement with 80% power at $\alpha = 0.05$, a test set of approximately $N \approx 280$ queries would be required."*

We execute a forensic verification using the standard Lachin (1992) and Connor (1987) sample size formulas for McNemar's paired test:
$$N = \frac{\left( z_{\alpha/2} \sqrt{p_{\text{disc}}} + z_{\beta} \sqrt{p_{\text{disc}} - \Delta^2} \right)^2}{\Delta^2}$$
Where:
- $\Delta = p_{10} - p_{01} = \frac{8}{62} - \frac{3}{62} = \frac{5}{62} \approx 0.080645$
- $p_{\text{disc}} = p_{10} + p_{01} = \frac{11}{62} \approx 0.177419$
- Two-sided significance: $\alpha = 0.05 \implies z_{\alpha/2} = 1.95996$

### 4.2 Mathematical Resolution of the Discrepancy

Evaluating the formula under different target power specifications:

1. **At 90% Statistical Power** ($\beta = 0.10 \implies z_{\beta} = 1.28155$):
   $$N_{90\%} = \frac{\left( 1.95996 \times \sqrt{0.177419} + 1.28155 \times \sqrt{0.177419 - 0.080645^2} \right)^2}{(0.080645)^2}$$
   $$N_{90\%} = \frac{\left( 0.82557 + 0.52981 \right)^2}{0.0065036} = \frac{(1.35538)^2}{0.0065036} = \frac{1.83705}{0.0065036} = \mathbf{282.47} \approx \mathbf{282.5}$$
2. **At 80% Statistical Power** ($\beta = 0.20 \implies z_{\beta} = 0.84162$):
   $$N_{80\%} = \frac{\left( 1.95996 \times 0.42121 + 0.84162 \times 0.41340 \right)^2}{0.0065036} = \frac{(0.82557 + 0.34792)^2}{0.0065036} = \frac{1.37706}{0.0065036} = \mathbf{211.74} \approx \mathbf{211.7}$$
   - With Edwards continuity correction ($N_{\text{cc}}$): $N_{\text{cc}} \approx \mathbf{235.8}$.
3. **If Erroneously Assuming Independent Two-Sample Test** (two independent binomial arms):
   - Required $N$ per arm: $N_1 = N_2 \approx 505$ queries ($N_{\text{total}} \approx 1,010$ queries).

### 4.3 Conclusion on Benchmark Power
- The cited number **$N \approx 280$** is mathematically verified: it represents the exact paired sample size required to achieve **90% statistical power** at two-sided $\alpha = 0.05$ ($N = 282.5$). The text incorrectly stated "80% power".
- Under standard **80% power**, the required paired benchmark size is **$N \approx 212$** ($N \approx 236$ with continuity correction).
- Regardless of whether 80% ($N \approx 212$) or 90% ($N \approx 283$) power is specified, the benchmark of **$N = 62$ is severely underpowered** (empirical power at $N=62$ is approximately 32%).
- **Formal Recommendation**: A test benchmark of $N \ge 250\text{--}300$ supported queries is required to definitively establish statistical significance for an 8% accuracy delta at $p < 0.05$.

---

## 5. Calibration Interpretation & Discrepancy Forensic

### 5.1 Preservation of Primary Calibration Metrics ($N = 56$ Validation Set)

The reported calibration metrics on the held-out validation set are preserved exactly:

| Calibration Metric | Baseline R1 (LinearSVC) | Phase 4.1 Hybrid ($\alpha=0.50$) | Agent 2 Champion ($\alpha=0.10$) | Delta (Champ vs R1) |
| :--- | :---: | :---: | :---: | :---: |
| **Validation Accuracy** | 92.86% (52/56) | 92.86% (52/56) | 92.86% (52/56) | 0.00% |
| **Expected Calibration Error (5-Bin ECE)** | **22.44%** | 25.56% | **33.01%** | **+10.57% (Poorer)** |
| **Multiclass Brier Score** | **0.2006** | 0.2071 | **0.2555** | **+0.0549 (Poorer)** |
| **Mean Top Confidence (Correct Val Queries)** | 0.7102 $\pm$ 0.1397 | 0.6812 $\pm$ 0.1321 | 0.6106 $\pm$ 0.1202 | -0.0996 |
| **Mean Top Confidence (Incorrect Val Queries)** | 0.6266 $\pm$ 0.0677 | 0.5668 $\pm$ 0.0740 | 0.4410 $\pm$ 0.0964 | -0.1856 |
| **Confidence Separation ($\Delta_{\text{sep}}$)** | **+0.0835** | +0.1144 | **+0.1696** | **+0.0861 (Superior)** |

### 5.2 Forensic Investigation: Why the Champion is NOT Better Calibrated

> [!CAUTION]
> **Strict Correction**: The Champion Hybrid must **NOT** be described as "better calibrated". According to both canonical statistical definitions of calibration—Expected Calibration Error (ECE) and Multi-Class Brier Score—Baseline R1 is strictly superior ($22.44\%$ vs $33.01\%$ ECE, and $0.2006$ vs $0.2555$ Brier).

#### 1. The Probability Shrinkage Mechanism
Inspection of the reliability bins reveals why the Champion has higher ECE:

```
Bin 2 (0.20 < conf <= 0.40): Mean Conf = 36.31%  |  Empirical Acc = 66.67%  |  Gap = +30.35%
Bin 3 (0.40 < conf <= 0.60): Mean Conf = 50.83%  |  Empirical Acc = 88.89%  |  Gap = +38.06%
Bin 4 (0.60 < conf <= 0.80): Mean Conf = 69.33%  |  Empirical Acc = 100.0%  |  Gap = +30.67%
Bin 5 (0.80 < conf <= 1.00): Zero samples (Max predicted probability on val is 0.7932)
```

- In every single populated bin, empirical accuracy is **30 to 38 percentage points higher** than predicted confidence.
- The MiniLM classification head outputs a 7-class softmax distribution where probability mass is diffused across competing remote sensing task heads. When linearly combined with LinearSVC ($0.90 \times P_{\text{MiniLM}} + 0.10 \times P_{\text{LinearSVC}}$), the resulting maximum confidence is compressed toward the $0.50\text{--}0.70$ interval.
- Because ECE measures absolute deviation from the diagonal ($|\text{acc}(B) - \text{conf}(B)|$), this severe **underconfidence** directly inflates ECE to 33.01%.

#### 2. The Distinction Between Calibration and Separation
- **Calibration** measures whether $P(\hat{Y} = Y \mid \hat{P} = p) = p$. On this axis, Baseline R1 is superior.
- **Separation / Discrimination** measures whether correct predictions have systematically higher confidence than incorrect predictions ($\Delta_{\text{sep}} = \bar{p}_{\text{correct}} - \bar{p}_{\text{incorrect}}$).
- On separation, the Champion is vastly superior:
  - Baseline R1: $\Delta_{\text{sep}} = 0.7102 - 0.6266 = \mathbf{+0.0835}$
  - Champion: $\Delta_{\text{sep}} = 0.6106 - 0.4410 = \mathbf{+0.1696}$ (**2.03x larger separation**)
- For threshold-based rejection ($\tau = 0.45$), separation is what enables error filtering: the Champion places incorrect predictions at a mean confidence of **0.4410** (below the 0.45 threshold), whereas Baseline R1 assigns incorrect predictions a mean confidence of **0.6266** (far above threshold).
- **Summary**: The Champion is **poorly calibrated (underconfident)**, but **highly discriminative**.

---

## 6. Audit Deliverables Manifest

The following deliverables have been generated and committed to branch `research/router-optimization`:

1. [ROUTER_STATISTICAL_CORRECTION_REPORT.md](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_STATISTICAL_CORRECTION_REPORT.md) — This authoritative report.
2. [ROUTER_PAIRED_BOOTSTRAP_REPRODUCIBLE.py](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_PAIRED_BOOTSTRAP_REPRODUCIBLE.py) — Self-contained, executable paired bootstrap script (`seed=42`, $B=10,000$).
3. [ROUTER_PAIRED_BOOTSTRAP_RESULTS.json](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_PAIRED_BOOTSTRAP_RESULTS.json) — Complete machine-readable JSON containing all bootstrap distributions and exact McNemar metrics.
4. [ROUTER_CORRECTED_METRICS.csv](file:///c:/Users/B%20NAVANEETH/SatQueryAI/ROUTER_CORRECTED_METRICS.csv) — Comprehensive standardized metrics table with explicit formulas, denominators, and statistical bounds.

---

## 7. Final Concise Verdict

### Final Status: **VERIFIED IN RESEARCH STANDBY**

All statistical inconsistencies across McNemar $p$-values, bootstrap distributions, power calculations, rejection denominators, and calibration interpretations have been mathematically audited, corrected, and reconciled into reproducible code and machine-readable artifacts.

In strict compliance with governance rules:
- **Zero Retraining**: Model checkpoints remain pristine and untouched.
- **Zero Architecture Changes**: No new model architecture introduced.
- **Zero Test Tuning**: Thresholds remain fixed from validation data.
- **Zero Branch Merging**: No merge into `main` has occurred.
- **Zero V1 / Bundle Modification**: `artifacts/` and `dist_bundle/` remain strictly read-only.
- The router remains safely staged in **Research Standby** on branch `research/router-optimization`.

*Report Certified by Agent 2 (Query Router Optimization Specialist)*
