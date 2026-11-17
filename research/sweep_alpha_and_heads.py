"""
Systematic Alpha Sweep and Head Evaluation
Evaluates R1, optimized MiniLM head, and hybrid across alpha grid.
"""

import json
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

def get_minilm_embeddings(texts, encoder, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def main():
    # 1. Load Data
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

    # Load MiniLM backbone
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    X_train_emb = get_minilm_embeddings(X_train_text, encoder, tokenizer)
    X_val_emb = get_minilm_embeddings(X_val_text, encoder, tokenizer)
    supp_emb = get_minilm_embeddings(supp_texts, encoder, tokenizer)
    unsupp_emb = get_minilm_embeddings(unsupp_texts, encoder, tokenizer)

    # 2. Existing Models
    r1_model = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_orig = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    classes = r1_model.classes_

    # Fit optimized MiniLM head (C=2.0 or 5.0, cv=5, class_weight='balanced', method='sigmoid')
    # Note: method='sigmoid' produces smoother posterior probabilities than isotonic, which helps rejection!
    opt_minilm_head = CalibratedClassifierCV(
        estimator=LinearSVC(C=2.0, class_weight="balanced", random_state=42, dual=False, max_iter=3000),
        method="sigmoid",
        cv=5
    )
    opt_minilm_head.fit(X_train_emb, y_train)

    # Predictions & Probabilities
    r1_val_p = r1_model.predict_proba(X_val_text)
    r1_supp_p = r1_model.predict_proba(supp_texts)
    r1_unsupp_p = r1_model.predict_proba(unsupp_texts)

    m_orig_val_p = minilm_orig.predict_proba(X_val_emb)
    m_orig_supp_p = minilm_orig.predict_proba(supp_emb)
    m_orig_unsupp_p = minilm_orig.predict_proba(unsupp_emb)

    m_opt_val_p = opt_minilm_head.predict_proba(X_val_emb)
    m_opt_supp_p = opt_minilm_head.predict_proba(supp_emb)
    m_opt_unsupp_p = opt_minilm_head.predict_proba(unsupp_emb)

    print("=" * 80)
    print("COMPARISON: ORIGINAL MINILM HEAD VS. OPTIMIZED MINILM HEAD")
    print("=" * 80)
    for name, (val_p, supp_p, unsupp_p) in [
        ("Original MiniLM Head", (m_orig_val_p, m_orig_supp_p, m_orig_unsupp_p)),
        ("Optimized MiniLM Head (C=2, balanced, cv=5, sigmoid)", (m_opt_val_p, m_opt_supp_p, m_opt_unsupp_p))
    ]:
        val_preds = classes[np.argmax(val_p, axis=1)]
        val_acc = accuracy_score(y_val, val_preds)
        val_mf1 = f1_score(y_val, val_preds, average="macro")
        
        supp_preds = classes[np.argmax(supp_p, axis=1)]
        supp_acc = accuracy_score(supp_labels, supp_preds)
        supp_wf1 = f1_score(supp_labels, supp_preds, average="weighted")
        
        unsupp_max = unsupp_p.max(axis=1)
        unsupp_sort = np.sort(unsupp_p, axis=1)
        unsupp_margin = unsupp_sort[:, -1] - unsupp_sort[:, -2]
        rej_50_10 = ((unsupp_max < 0.50) | (unsupp_margin < 0.10)).sum() / len(unsupp_p)
        rej_45 = (unsupp_max < 0.45).sum() / len(unsupp_p)
        
        print(f"\n{name}:")
        print(f"  Val Acc: {val_acc*100:.2f}%, Val Macro F1: {val_mf1*100:.2f}%")
        print(f"  Supp Test Acc: {supp_acc*100:.2f}%, Supp Weighted F1: {supp_wf1*100:.2f}%")
        print(f"  Unsupp Rejection (<0.45): {rej_45*100:.2f}%, Rejection (50/10): {rej_50_10*100:.2f}%")

    print("\n" + "=" * 80)
    print("ALPHA SWEEP ON VALIDATION SET (R1 vs Optimized MiniLM)")
    print("=" * 80)
    alpha_grid = np.linspace(0.0, 1.0, 21)
    results = []
    for a in alpha_grid:
        h_val = a * r1_val_p + (1.0 - a) * m_opt_val_p
        preds = classes[np.argmax(h_val, axis=1)]
        acc = accuracy_score(y_val, preds)
        mf1 = f1_score(y_val, preds, average="macro")

        # Evaluate test on same alpha
        h_supp = a * r1_supp_p + (1.0 - a) * m_opt_supp_p
        s_preds = classes[np.argmax(h_supp, axis=1)]
        s_acc = accuracy_score(supp_labels, s_preds)
        s_wf1 = f1_score(supp_labels, s_preds, average="weighted")

        h_unsupp = a * r1_unsupp_p + (1.0 - a) * m_opt_unsupp_p
        u_max = h_unsupp.max(axis=1)
        u_sort = np.sort(h_unsupp, axis=1)
        u_mar = u_sort[:, -1] - u_sort[:, -2]
        rej_45 = (u_max < 0.45).sum() / len(u_max)
        rej_50_10 = ((u_max < 0.50) | (u_mar < 0.10)).sum() / len(u_max)

        results.append({
            "alpha": round(a, 2),
            "val_acc": round(acc * 100, 2),
            "val_mf1": round(mf1 * 100, 2),
            "supp_acc": round(s_acc * 100, 2),
            "supp_wf1": round(s_wf1 * 100, 2),
            "rej_45": round(rej_45 * 100, 2),
            "rej_50_10": round(rej_50_10 * 100, 2)
        })

    df_sweep = pd.DataFrame(results)
    print(df_sweep.to_string(index=False))

if __name__ == "__main__":
    main()
