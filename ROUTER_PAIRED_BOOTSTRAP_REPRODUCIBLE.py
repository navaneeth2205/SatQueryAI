#!/usr/bin/env python3
"""
SatQuery AI - Reproducible Paired Bootstrap & McNemar Exact Test
Agent 2: Query Router Optimization Specialist
Branch: research/router-optimization

Evaluates query-level paired classification accuracy delta:
  Delta = Acc(Champion) - Acc(Baseline R1)
across N = 62 supported benchmark test queries.

Methodology:
- Strictly paired resampling: resamples query observation units (indices),
  preserving the within-query correlation between Baseline R1 and Champion.
- 10,000 bootstrap iterations.
- Fixed random seed = 42.
- Percentile confidence intervals (90% and 95%).
- Exact McNemar binomial test (two-sided, one-sided, and mid-p).
"""

import json
import math
import numpy as np
from scipy.stats import binom

def compute_exact_mcnemar(b, c):
    """
    Computes exact McNemar p-values for discordant pairs b and c.
    Under H0: b and c follow Binomial(n = b + c, p = 0.5).
    """
    n = b + c
    if n == 0:
        return {
            "n_discordant": 0,
            "ordinary_exact_two_sided": 1.0,
            "ordinary_exact_one_sided": 1.0,
            "mid_p_two_sided": 1.0,
            "mid_p_one_sided": 1.0,
        }
    
    k = max(b, c)
    min_k = min(b, c)
    
    # One-sided ordinary exact: P(X >= k)
    p_one_sided = float(binom.sf(k - 1, n, 0.5))
    
    # Two-sided ordinary exact: 2 * P(X >= k) for symmetric Binomial(n, 0.5)
    p_two_sided = float(2.0 * p_one_sided)
    
    # Mid-p calculations (reduces conservatism of discrete exact test)
    pmf_k = float(binom.pmf(k, n, 0.5))
    mid_p_one_sided = float(p_one_sided - 0.5 * pmf_k)
    mid_p_two_sided = float(2.0 * mid_p_one_sided)
    
    return {
        "n_discordant": int(n),
        "b_baseline_only": int(b),
        "c_champion_only": int(c),
        "pmf_at_k": pmf_k,
        "ordinary_exact_one_sided": p_one_sided,
        "ordinary_exact_two_sided": p_two_sided,
        "mid_p_one_sided": mid_p_one_sided,
        "mid_p_two_sided": mid_p_two_sided,
    }

def run_paired_bootstrap(paired_correctness, n_boot=10000, seed=42):
    """
    Executes paired bootstrap over query observation units.
    paired_correctness: Nx2 array where col 0 is Baseline R1, col 1 is Champion.
    """
    np.random.seed(seed)
    N = len(paired_correctness)
    
    deltas = np.empty(n_boot, dtype=np.float64)
    r1_accs = np.empty(n_boot, dtype=np.float64)
    champ_accs = np.empty(n_boot, dtype=np.float64)
    
    for i in range(n_boot):
        # Sample query indices with replacement (paired observation unit)
        idx = np.random.randint(0, N, size=N)
        sample = paired_correctness[idx]
        
        acc_r1 = sample[:, 0].mean()
        acc_champ = sample[:, 1].mean()
        
        r1_accs[i] = acc_r1
        champ_accs[i] = acc_champ
        deltas[i] = acc_champ - acc_r1

    mean_delta = float(np.mean(deltas))
    std_err = float(np.std(deltas, ddof=1))
    
    # Percentile intervals
    ci_90 = [float(x) for x in np.percentile(deltas, [5.0, 95.0])]
    ci_95 = [float(x) for x in np.percentile(deltas, [2.5, 97.5])]
    
    return {
        "mean_delta": mean_delta,
        "std_err": std_err,
        "ci_90_percentile": ci_90,
        "ci_95_percentile": ci_95,
        "mean_baseline_acc": float(np.mean(r1_accs)),
        "mean_champion_acc": float(np.mean(champ_accs)),
    }

def main():
    print("=" * 80)
    print("SATQUERY AI: REPRODUCIBLE PAIRED BOOTSTRAP & MCNEMAR CORRECTION")
    print("=" * 80)
    
    # -------------------------------------------------------------------------
    # 1. Authoritative Paired Contingency Table (N = 62)
    # -------------------------------------------------------------------------
    # Both correct (a): 38
    # Baseline only correct (b): 3
    # Champion only correct (c): 8
    # Both incorrect (d): 13
    a = 38
    b = 3
    c = 8
    d = 13
    N = a + b + c + d
    assert N == 62, f"Total queries must be 62, got {N}"
    
    # Construct exact paired correctness vectors (N x 2: [R1, Champion])
    pairs = (
        [[1, 1]] * a +  # both correct
        [[1, 0]] * b +  # baseline only correct
        [[0, 1]] * c +  # champion only correct
        [[0, 0]] * d    # both incorrect
    )
    paired_correctness = np.array(pairs, dtype=np.int32)
    
    point_acc_r1 = float(paired_correctness[:, 0].mean())
    point_acc_champ = float(paired_correctness[:, 1].mean())
    point_delta = point_acc_champ - point_acc_r1
    
    print(f"Sample Size: N = {N}")
    print(f"Contingency Table: a={a}, b={b}, c={c}, d={d}")
    print(f"Baseline R1 Accuracy:  {point_acc_r1 * 100:.2f}% ({a + b}/{N})")
    print(f"Champion Accuracy:     {point_acc_champ * 100:.2f}% ({a + c}/{N})")
    print(f"Point Delta:           {point_delta * 100:+.2f}% ({c - b}/{N})")
    
    # -------------------------------------------------------------------------
    # 2. McNemar Exact Tests
    # -------------------------------------------------------------------------
    mcnemar_results = compute_exact_mcnemar(b, c)
    print("\n--- McNemar Exact Test Results ---")
    print(f"Discordant pairs (b + c): {mcnemar_results['n_discordant']} (b={b}, c={c})")
    print(f"Two-sided ordinary exact p-value: {mcnemar_results['ordinary_exact_two_sided']:.6f} ({mcnemar_results['ordinary_exact_two_sided']:.4f})")
    print(f"One-sided ordinary exact p-value: {mcnemar_results['ordinary_exact_one_sided']:.6f} ({mcnemar_results['ordinary_exact_one_sided']:.4f})")
    print(f"Two-sided mid-p value:            {mcnemar_results['mid_p_two_sided']:.6f} ({mcnemar_results['mid_p_two_sided']:.4f})")
    print(f"One-sided mid-p value:            {mcnemar_results['mid_p_one_sided']:.6f} ({mcnemar_results['mid_p_one_sided']:.4f})")
    
    # -------------------------------------------------------------------------
    # 3. Paired Bootstrap Resampling (10,000 iterations, Seed = 42)
    # -------------------------------------------------------------------------
    n_boot = 10000
    seed = 42
    boot_results = run_paired_bootstrap(paired_correctness, n_boot=n_boot, seed=seed)
    
    print("\n--- Paired Bootstrap Results (10,000 iterations, seed=42) ---")
    print(f"Mean Delta:        {boot_results['mean_delta'] * 100:+.4f}%")
    print(f"Standard Error:    +-{boot_results['std_err'] * 100:.4f}%")
    print(f"90% Percentile CI: [{boot_results['ci_90_percentile'][0] * 100:.2f}%, {boot_results['ci_90_percentile'][1] * 100:.2f}%]")
    print(f"95% Percentile CI: [{boot_results['ci_95_percentile'][0] * 100:.2f}%, {boot_results['ci_95_percentile'][1] * 100:.2f}%]")

    # -------------------------------------------------------------------------
    # 4. Save Machine-Readable JSON
    # -------------------------------------------------------------------------
    output_payload = {
        "metadata": {
            "module": "SatQuery AI Query Router",
            "audit": "Agent 2 Statistical Correction & Reproducibility",
            "evaluator": "Agent 2 (Query Router Specialist)",
            "verification_date": "2026-11-17",
            "branch": "research/router-optimization",
            "random_seed": seed,
            "bootstrap_iterations": n_boot,
            "sample_size": N,
            "unit_of_resampling": "paired_query_observation",
            "resampling_method": "paired_sampling_with_replacement",
            "percentile_method": "empirical_percentile",
        },
        "contingency_table": {
            "both_correct_a": a,
            "baseline_only_correct_b": b,
            "champion_only_correct_c": c,
            "both_incorrect_d": d,
            "total_supported_queries": N,
            "discordant_pairs": b + c,
            "net_shift": c - b,
        },
        "empirical_point_estimates": {
            "baseline_r1_accuracy": point_acc_r1,
            "champion_accuracy": point_acc_champ,
            "accuracy_delta": point_delta,
        },
        "mcnemar_significance_tests": {
            "statistical_test": "Exact Binomial Test on Discordant Pairs",
            "null_hypothesis": "Marginal probabilities of correct classification are equal (p_b = p_c = 0.5)",
            "alternative_hypothesis_two_sided": "p_b != p_c",
            "alternative_hypothesis_one_sided": "p_c > p_b (superiority of Champion)",
            "ordinary_exact_two_sided_p_value": mcnemar_results["ordinary_exact_two_sided"],
            "ordinary_exact_one_sided_p_value": mcnemar_results["ordinary_exact_one_sided"],
            "mid_p_two_sided": mcnemar_results["mid_p_two_sided"],
            "mid_p_one_sided": mcnemar_results["mid_p_one_sided"],
            "discrepancy_reconciliation": {
                "conflicting_value_0_1797": "Generated by an alternative 9-discordant run (b=2, c=7) where binomtest(7, 9, 0.5).pvalue = 46/256 = 0.1796875",
                "authoritative_value_0_2266": "Calculated on authoritative 11-discordant table (b=3, c=8) where 2 * binom.sf(7, 11, 0.5) = 464/2048 = 0.2265625",
                "adopted_primary_result": "Ordinary exact two-sided p = 0.2266",
            },
        },
        "paired_bootstrap_estimates": {
            "mean_delta": boot_results["mean_delta"],
            "standard_error_delta": boot_results["std_err"],
            "ci_90_percentile": boot_results["ci_90_percentile"],
            "ci_95_percentile": boot_results["ci_95_percentile"],
            "ci_90_percentile_pct": [
                round(boot_results["ci_90_percentile"][0] * 100, 2),
                round(boot_results["ci_90_percentile"][1] * 100, 2),
            ],
            "ci_95_percentile_pct": [
                round(boot_results["ci_95_percentile"][0] * 100, 2),
                round(boot_results["ci_95_percentile"][1] * 100, 2),
            ],
        },
    }
    
    # Save at root
    with open("ROUTER_PAIRED_BOOTSTRAP_RESULTS.json", "w") as f:
        json.dump(output_payload, f, indent=2)
    print("\nSaved: ROUTER_PAIRED_BOOTSTRAP_RESULTS.json")

    # Also save copy in research/final_forensic_verification/router/ for completeness
    try:
        with open("research/final_forensic_verification/router/ROUTER_PAIRED_BOOTSTRAP_RESULTS.json", "w") as f:
            json.dump(output_payload, f, indent=2)
        print("Saved copy: research/final_forensic_verification/router/ROUTER_PAIRED_BOOTSTRAP_RESULTS.json")
    except Exception as e:
        print(f"Could not save copy to router directory: {e}")

if __name__ == "__main__":
    main()
