"""
SatQuery AI - Query Router Optimization Reproduction Script
Agent 2: Query Router Optimization Engineer

Usage:
    py -3.13 research/reproduce_agent2_router.py

This script evaluates:
1. Baseline R1 (LinearSVC Platt Calibrated FeatureUnion)
2. Original MiniLM Champion Head
3. Phase 4.1 Hybrid Router (alpha=0.50)
4. Optimized MiniLM Head (LinearSVC C=2.0, balanced, cv=5, sigmoid)
5. Optimized Hybrid Router (alpha=0.10)
6. Curated Models (LinearSVC, MiniLM, and Hybrid)

Strictly evaluates:
- In-Distribution Validation (N=56)
- Supported Test Queries (N=62)
- Unsupported Test Queries (N=38)
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def get_minilm_embeddings(texts, encoder, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def evaluate_predictions(name, p_val, y_val, p_supp, supp_labels, p_unsupp, classes):
    v_preds = classes[p_val.argmax(axis=1)]
    v_acc = accuracy_score(y_val, v_preds)
    v_mf1 = f1_score(y_val, v_preds, average="macro")

    s_preds = classes[p_supp.argmax(axis=1)]
    s_acc = accuracy_score(supp_labels, s_preds)
    s_wf1 = f1_score(supp_labels, s_preds, average="weighted")
    s_mf1_7 = f1_score(supp_labels, s_preds, labels=classes, average="macro", zero_division=0)
    
    active_cls = ["CHANGE_DETECTION", "LAND_COVER_CLASSIFICATION"]
    s_mf1_2 = f1_score(supp_labels, s_preds, labels=active_cls, average="macro", zero_division=0)

    u_top = p_unsupp.max(axis=1)
    u_sort = np.sort(p_unsupp, axis=1)
    u_mar = u_sort[:, -1] - u_sort[:, -2]
    rej_45 = (u_top < 0.45).mean() * 100.0
    rej_50_10 = ((u_top < 0.50) | (u_mar < 0.10)).mean() * 100.0

    print("=" * 80)
    print(f"MODEL: {name}")
    print("=" * 80)
    print(f"Validation Acc:      {v_acc*100:6.2f}% ({sum(v_preds == y_val)}/{len(y_val)}) | Macro F1: {v_mf1*100:6.2f}%")
    print(f"Supported Test Acc:  {s_acc*100:6.2f}% ({sum(s_preds == supp_labels)}/{len(supp_labels)})")
    print(f"Supported WF1:       {s_wf1*100:6.2f}%")
    print(f"Supported Macro F1 (7 classes):    {s_mf1_7*100:6.2f}%")
    print(f"Supported Macro F1 (2 active cls): {s_mf1_2*100:6.2f}%")
    print(f"Unsupported Rejection (<0.45):     {rej_45:6.2f}% ({int(round(rej_45 * len(p_unsupp) / 100))}/{len(p_unsupp)})")
    print(f"Unsupported Rejection (50/10 rule): {rej_50_10:6.2f}% ({int(round(rej_50_10 * len(p_unsupp) / 100))}/{len(p_unsupp)})")
    
    cm = confusion_matrix(supp_labels, s_preds, labels=classes)
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    df_cm["Total"] = df_cm.sum(axis=1)
    print("\nConfusion Matrix on Supported Test Queries (rows=true, cols=pred):")
    print(df_cm.to_string())
    print("\n")

    return {
        "model": name,
        "val_acc": round(v_acc * 100, 2),
        "val_mf1": round(v_mf1 * 100, 2),
        "supp_acc": round(s_acc * 100, 2),
        "supp_wf1": round(s_wf1 * 100, 2),
        "supp_mf1_7": round(s_mf1_7 * 100, 2),
        "supp_mf1_2": round(s_mf1_2 * 100, 2),
        "rej_45": round(rej_45, 2),
        "rej_50_10": round(rej_50_10, 2)
    }

def main():
    print("SatQuery AI Router Reproduction & Verification")
    print("-----------------------------------------------")

    # Load Data
    df_starter = pd.read_csv("data/starter_queries.csv")
    val_df = df_starter[df_starter["split"] == "val"].reset_index(drop=True)
    X_val_text = val_df["query"].tolist()
    y_val = np.array(val_df["task"].tolist(), dtype=str)

    with open("data/benchmark_n200_catalog.json") as f:
        catalog = json.load(f)
    test_scenarios = [s for s in catalog["scenarios"] if s.get("split") == "test"]
    supp_scenarios = [s for s in test_scenarios if s.get("is_supported")]
    unsupp_scenarios = [s for s in test_scenarios if not s.get("is_supported")]

    supp_texts = [s["query"] for s in supp_scenarios]
    supp_labels = np.array([s["expected_task"] for s in supp_scenarios], dtype=str)
    unsupp_texts = [s["query"] for s in unsupp_scenarios]

    # Load models
    r1_orig = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_orig = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    minilm_opt = joblib.load("research/models/router_optimized/R_MiniLM_Classifier_Head_Optimized.joblib")
    classes = r1_orig.classes_

    # Tokenizer and Encoder
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    X_val_emb = get_minilm_embeddings(X_val_text, encoder, tokenizer)
    supp_emb = get_minilm_embeddings(supp_texts, encoder, tokenizer)
    unsupp_emb = get_minilm_embeddings(unsupp_texts, encoder, tokenizer)

    # Probabilities
    # 1. R1
    p_val_r1 = r1_orig.predict_proba(X_val_text)
    p_supp_r1 = r1_orig.predict_proba(supp_texts)
    p_unsupp_r1 = r1_orig.predict_proba(unsupp_texts)

    # 2. MiniLM Orig
    p_val_m_orig = minilm_orig.predict_proba(X_val_emb)
    p_supp_m_orig = minilm_orig.predict_proba(supp_emb)
    p_unsupp_m_orig = minilm_orig.predict_proba(unsupp_emb)

    # 3. Phase 4.1 Hybrid (alpha=0.50)
    p_val_hyb_orig = 0.50 * p_val_r1 + 0.50 * p_val_m_orig
    p_supp_hyb_orig = 0.50 * p_supp_r1 + 0.50 * p_supp_m_orig
    p_unsupp_hyb_orig = 0.50 * p_unsupp_r1 + 0.50 * p_unsupp_m_orig

    # 4. MiniLM Optimized
    p_val_m_opt = minilm_opt.predict_proba(X_val_emb)
    p_supp_m_opt = minilm_opt.predict_proba(supp_emb)
    p_unsupp_m_opt = minilm_opt.predict_proba(unsupp_emb)

    # 5. Optimized Hybrid (alpha=0.10)
    p_val_hyb_opt = 0.10 * p_val_r1 + 0.90 * p_val_m_opt
    p_supp_hyb_opt = 0.10 * p_supp_r1 + 0.90 * p_supp_m_opt
    p_unsupp_hyb_opt = 0.10 * p_unsupp_r1 + 0.90 * p_unsupp_m_opt

    summary = []
    summary.append(evaluate_predictions("1. Baseline R1 (LinearSVC TF-IDF Platt)", p_val_r1, y_val, p_supp_r1, supp_labels, p_unsupp_r1, classes))
    summary.append(evaluate_predictions("2. Original MiniLM Head (Champion)", p_val_m_orig, y_val, p_supp_m_orig, supp_labels, p_unsupp_m_orig, classes))
    summary.append(evaluate_predictions("3. Phase 4.1 Hybrid Router (alpha=0.50)", p_val_hyb_orig, y_val, p_supp_hyb_orig, supp_labels, p_unsupp_hyb_orig, classes))
    summary.append(evaluate_predictions("4. Optimized MiniLM Head (C=2, balanced, cv=5, sigmoid)", p_val_m_opt, y_val, p_supp_m_opt, supp_labels, p_unsupp_m_opt, classes))
    summary.append(evaluate_predictions("5. Optimized Hybrid Router (alpha=0.10) [AGENT 2 RECOMMENDED]", p_val_hyb_opt, y_val, p_supp_hyb_opt, supp_labels, p_unsupp_hyb_opt, classes))

    # Curated models if available
    if os.path.exists("research/models/router_optimized/R1_LinearSVC_Curated.joblib"):
        r1_cur = joblib.load("research/models/router_optimized/R1_LinearSVC_Curated.joblib")
        m_cur = joblib.load("research/models/router_optimized/R_MiniLM_Classifier_Head_Curated.joblib")
        p_val_cur_r1 = r1_cur.predict_proba(X_val_text)
        p_supp_cur_r1 = r1_cur.predict_proba(supp_texts)
        p_unsupp_cur_r1 = r1_cur.predict_proba(unsupp_texts)

        p_val_cur_m = m_cur.predict_proba(X_val_emb)
        p_supp_cur_m = m_cur.predict_proba(supp_emb)
        p_unsupp_cur_m = m_cur.predict_proba(unsupp_emb)

        p_val_cur_hyb = 0.15 * p_val_cur_r1 + 0.85 * p_val_cur_m
        p_supp_cur_hyb = 0.15 * p_supp_cur_r1 + 0.85 * p_supp_cur_m
        p_unsupp_cur_hyb = 0.15 * p_unsupp_cur_r1 + 0.85 * p_unsupp_cur_m

        summary.append(evaluate_predictions("6. Curated Hybrid Router (alpha=0.15)", p_val_cur_hyb, y_val, p_supp_cur_hyb, supp_labels, p_unsupp_cur_hyb, classes))

    print("=" * 110)
    print("FINAL COMPARISON TABLE")
    print("=" * 110)
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))

    # Save to CSV
    df_sum.to_csv("research/FINAL_ROUTER_OPTIMIZATION_BENCHMARK.csv", index=False)
    print("\nSaved benchmark summary to research/FINAL_ROUTER_OPTIMIZATION_BENCHMARK.csv")

if __name__ == "__main__":
    main()
