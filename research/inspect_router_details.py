"""
Detailed Router Inspection & Baseline Audit
Evaluates R1 (TF-IDF LinearSVC), MiniLM, and Hybrid across validation and test splits.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

def get_minilm_embeddings(texts, encoder, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def main():
    # 1. Load data
    df_starter = pd.read_csv("data/starter_queries.csv")
    val_df = df_starter[df_starter["split"] == "val"].reset_index(drop=True)
    val_texts = val_df["query"].tolist()
    val_labels = val_df["task"].tolist()

    with open("data/benchmark_n200_catalog.json") as f:
        catalog = json.load(f)
    test_scenarios = [s for s in catalog["scenarios"] if s.get("split") == "test"]
    supp_scenarios = [s for s in test_scenarios if s.get("is_supported")]
    unsupp_scenarios = [s for s in test_scenarios if not s.get("is_supported")]

    supp_texts = [s["query"] for s in supp_scenarios]
    supp_labels = [s["expected_task"] for s in supp_scenarios]

    unsupp_texts = [s["query"] for s in unsupp_scenarios]

    # 2. Load models
    r1 = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_head = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    classes = r1.classes_

    # 3. Probabilities
    # Validation
    r1_val_p = r1.predict_proba(val_texts)
    val_emb = get_minilm_embeddings(val_texts, encoder, tokenizer)
    m_val_p = minilm_head.predict_proba(val_emb)
    h_val_p = 0.5 * r1_val_p + 0.5 * m_val_p

    # Supported Test
    r1_supp_p = r1.predict_proba(supp_texts)
    supp_emb = get_minilm_embeddings(supp_texts, encoder, tokenizer)
    m_supp_p = minilm_head.predict_proba(supp_emb)
    h_supp_p = 0.5 * r1_supp_p + 0.5 * m_supp_p

    # Unsupported Test
    r1_unsupp_p = r1.predict_proba(unsupp_texts)
    unsupp_emb = get_minilm_embeddings(unsupp_texts, encoder, tokenizer)
    m_unsupp_p = minilm_head.predict_proba(unsupp_emb)
    h_unsupp_p = 0.5 * r1_unsupp_p + 0.5 * m_unsupp_p

    models = {
        "R1 (LinearSVC Platt)": (r1_val_p, r1_supp_p, r1_unsupp_p),
        "MiniLM Champion Head": (m_val_p, m_supp_p, m_unsupp_p),
        "Calibrated Hybrid (alpha=0.50)": (h_val_p, h_supp_p, h_unsupp_p)
    }

    print("=" * 90)
    print("VERIFIED BASELINE AUDIT ACROSS ALL METRICS")
    print("=" * 90)

    for name, (val_p, supp_p, unsupp_p) in models.items():
        # Val metrics
        val_preds = classes[np.argmax(val_p, axis=1)]
        val_acc = accuracy_score(val_labels, val_preds)
        val_mf1 = f1_score(val_labels, val_preds, average="macro")
        val_wf1 = f1_score(val_labels, val_preds, average="weighted")

        # Supp metrics
        supp_preds = classes[np.argmax(supp_p, axis=1)]
        supp_acc = accuracy_score(supp_labels, supp_preds)
        supp_wf1 = f1_score(supp_labels, supp_preds, average="weighted")
        supp_mf1_7 = f1_score(supp_labels, supp_preds, labels=classes, average="macro", zero_division=0)
        supp_mf1_2 = f1_score(supp_labels, supp_preds, average="macro")

        # Unsupp metrics at thresh < 0.45
        unsupp_max_p = unsupp_p.max(axis=1)
        rej_45 = (unsupp_max_p < 0.45).sum() / len(unsupp_p)

        # Unsupp metrics with confidence + margin rule (tau_conf=0.50, tau_margin=0.10)
        unsupp_sorted = np.sort(unsupp_p, axis=1)
        unsupp_margins = unsupp_sorted[:, -1] - unsupp_sorted[:, -2]
        rej_rule_50_10 = ((unsupp_max_p < 0.50) | (unsupp_margins < 0.10)).sum() / len(unsupp_p)

        # R1 default rule (tau_conf=0.65, tau_margin=0.15)
        rej_rule_65_15 = ((unsupp_max_p < 0.65) | (unsupp_margins < 0.15)).sum() / len(unsupp_p)

        print(f"\n--- {name} ---")
        print(f"ID Val Acc (N=56)          : {val_acc*100:6.2f}% ({accuracy_score(val_labels, val_preds, normalize=False)}/56)")
        print(f"ID Val Macro F1 (N=56)      : {val_mf1*100:6.2f}%")
        print(f"ID Val Weighted F1 (N=56)   : {val_wf1*100:6.2f}%")
        print(f"Supported Test Acc (N=62)   : {supp_acc*100:6.2f}% ({accuracy_score(supp_labels, supp_preds, normalize=False)}/62)")
        print(f"Supported Weighted F1 (N=62): {supp_wf1*100:6.2f}%")
        print(f"Supported Macro F1 (7 cls)  : {supp_mf1_7*100:6.2f}%")
        print(f"Supported Macro F1 (2 cls)  : {supp_mf1_2*100:6.2f}%")
        print(f"Unsupported Rej (<0.45)     : {rej_45*100:6.2f}% ({(unsupp_max_p < 0.45).sum()}/38)")
        print(f"Unsupported Rej (50/10 rule): {rej_rule_50_10*100:6.2f}%")
        print(f"Unsupported Rej (65/15 rule): {rej_rule_65_15*100:6.2f}%")
        print(f"Mean Unsupp Max Prob        : {unsupp_max_p.mean():.4f}")

    # Inspect cohort breakdown for unsupported queries
    print("\n" + "=" * 90)
    print("UNSUPPORTED QUERIES COHORT BREAKDOWN (Hybrid Router probabilities)")
    print("=" * 90)
    unsupp_df = pd.DataFrame(unsupp_scenarios)
    for cohort, grp in unsupp_df.groupby("cohort"):
        idxs = grp.index.tolist()
        print(f"\nCohort: {cohort} (N={len(idxs)})")
        for idx in idxs:
            s = unsupp_scenarios[idx]
            p = h_unsupp_p[idx]
            sorted_p = np.sort(p)
            top_prob = sorted_p[-1]
            margin = sorted_p[-1] - sorted_p[-2]
            pred_cls = classes[np.argmax(p)]
            print(f"  [{s['scenario_id']}] exp={s['expected_task']} | pred={pred_cls} | top_prob={top_prob:.3f} | margin={margin:.3f} | query='{s['query'][:60]}'")

if __name__ == "__main__":
    main()
