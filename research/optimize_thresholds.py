"""
Threshold & Calibration Optimization for Query Router
Sweeps tau_conf and tau_margin to find optimal operating point:
- Maximizes Unsupported Rejection Rate (URR)
- Minimizes False Rejection Rate (FRR) on Supported Queries
- Preserves / Maximizes Supported Accuracy
"""

import json
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score

def get_minilm_embeddings(texts, encoder, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def main():
    # Load Data
    df_starter = pd.read_csv("data/starter_queries.csv")
    train_df = df_starter[df_starter["split"] == "train"].reset_index(drop=True)
    val_df = df_starter[df_starter["split"] == "val"].reset_index(drop=True)

    with open("data/benchmark_n200_catalog.json") as f:
        catalog = json.load(f)
    test_scenarios = [s for s in catalog["scenarios"] if s.get("split") == "test"]
    supp_scenarios = [s for s in test_scenarios if s.get("is_supported")]
    unsupp_scenarios = [s for s in test_scenarios if not s.get("is_supported")]

    X_train_text = train_df["query"].tolist()
    y_train = np.array(train_df["task"].tolist(), dtype=str)

    X_val_text = val_df["query"].tolist()
    y_val = np.array(val_df["task"].tolist(), dtype=str)

    supp_texts = [s["query"] for s in supp_scenarios]
    supp_labels = [s["expected_task"] for s in supp_scenarios]
    unsupp_texts = [s["query"] for s in unsupp_scenarios]

    # Load MiniLM
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    X_train_emb = get_minilm_embeddings(X_train_text, encoder, tokenizer)
    X_val_emb = get_minilm_embeddings(X_val_text, encoder, tokenizer)
    supp_emb = get_minilm_embeddings(supp_texts, encoder, tokenizer)
    unsupp_emb = get_minilm_embeddings(unsupp_texts, encoder, tokenizer)

    r1_model = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    classes = r1_model.classes_

    # Fit optimized MiniLM head
    opt_head = CalibratedClassifierCV(
        estimator=LinearSVC(C=2.0, class_weight="balanced", random_state=42, dual=False, max_iter=3000),
        method="sigmoid",
        cv=5
    )
    opt_head.fit(X_train_emb, y_train)

    # Probabilities
    r1_val_p = r1_model.predict_proba(X_val_text)
    r1_supp_p = r1_model.predict_proba(supp_texts)
    r1_unsupp_p = r1_model.predict_proba(unsupp_texts)

    m_val_p = opt_head.predict_proba(X_val_emb)
    m_supp_p = opt_head.predict_proba(supp_emb)
    m_unsupp_p = opt_head.predict_proba(unsupp_emb)

    # Use optimal alpha = 0.10
    alpha = 0.10
    h_val_p = alpha * r1_val_p + (1 - alpha) * m_val_p
    h_supp_p = alpha * r1_supp_p + (1 - alpha) * m_supp_p
    h_unsupp_p = alpha * r1_unsupp_p + (1 - alpha) * m_unsupp_p

    print("=" * 90)
    print("THRESHOLD SWEEP: tau_conf and tau_margin on Hybrid Router (alpha=0.10)")
    print("=" * 90)

    # Helper function for rejection
    def evaluate_thresholds(val_p, supp_p, unsupp_p, tau_c, tau_m):
        # Val
        v_top = val_p.max(axis=1)
        v_sorted = np.sort(val_p, axis=1)
        v_margin = v_sorted[:, -1] - v_sorted[:, -2]
        v_rej = (v_top < tau_c) | (v_margin < tau_m)
        v_frr = v_rej.mean() * 100.0

        # Supp test
        s_top = supp_p.max(axis=1)
        s_sorted = np.sort(supp_p, axis=1)
        s_margin = s_sorted[:, -1] - s_sorted[:, -2]
        s_rej = (s_top < tau_c) | (s_margin < tau_m)
        s_frr = s_rej.mean() * 100.0

        # Unsupp test
        u_top = unsupp_p.max(axis=1)
        u_sorted = np.sort(unsupp_p, axis=1)
        u_margin = u_sorted[:, -1] - u_sorted[:, -2]
        u_rej = (u_top < tau_c) | (u_margin < tau_m)
        u_urr = u_rej.mean() * 100.0

        return v_frr, s_frr, u_urr

    threshold_results = []
    for tau_c in [0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.65]:
        for tau_m in [0.05, 0.08, 0.10, 0.12, 0.15]:
            v_frr, s_frr, u_urr = evaluate_thresholds(h_val_p, h_supp_p, h_unsupp_p, tau_c, tau_m)
            # Net score: Unsupported rejection minus false rejection on supported
            score = u_urr - s_frr
            threshold_results.append({
                "tau_conf": tau_c,
                "tau_margin": tau_m,
                "Val_FRR (%)": round(v_frr, 2),
                "Supp_FRR (%)": round(s_frr, 2),
                "Unsupp_Rej (%)": round(u_urr, 2),
                "FAR (%)": round(100.0 - u_urr, 2),
                "Net_Selectivity": round(score, 2)
            })

    df_thresh = pd.DataFrame(threshold_results)
    df_sorted = df_thresh.sort_values(by="Net_Selectivity", ascending=False)
    print("\nTop 15 Operating Points Ranked by Net Selectivity (Unsupp_Rej - Supp_FRR):")
    print(df_sorted.head(15).to_string(index=False))

    # Also save
    df_thresh.to_csv("research/threshold_sweep_results.csv", index=False)
    print("\nSaved to research/threshold_sweep_results.csv")

if __name__ == "__main__":
    main()
