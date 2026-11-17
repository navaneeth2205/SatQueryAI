"""
SatQuery AI — Reconstruct exact Hybrid Router Confusion Matrix directly from raw predictions.
"""

import json
import joblib
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_recall_fscore_support

def main():
    with open("data/benchmark_n200_catalog.json") as f:
        cat = json.load(f)
    scenarios = [s for s in cat["scenarios"] if s.get("split") == "test"]
    is_supported = np.array([s.get("is_supported", False) for s in scenarios])
    supp_idx = np.where(is_supported)[0]
    supp_scenarios = [scenarios[i] for i in supp_idx]
    supp_texts = [s["query"] for s in supp_scenarios]
    supp_true = [s.get("expected_task") for s in supp_scenarios]

    print(f"Total supported test samples: {len(supp_true)}")
    print("Class counts in true labels:")
    print(pd.Series(supp_true).value_counts())

    r1 = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    m_head = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    enc.eval()

    inputs = tok(supp_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        out = enc(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1).cpu().numpy()

    classes = r1.classes_
    r1_p = r1.predict_proba(supp_texts)
    minilm_p = m_head.predict_proba(emb)
    hybrid_p = 0.50 * r1_p + 0.50 * minilm_p

    hybrid_preds = classes[np.argmax(hybrid_p, axis=1)]

    cm = confusion_matrix(supp_true, hybrid_preds, labels=classes)
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    df_cm["Row_Total"] = df_cm.sum(axis=1)
    
    print("\nExact Confusion Matrix (Rows = True, Columns = Pred):")
    print(df_cm.to_string())
    
    col_totals = df_cm.sum(axis=0)
    print("\nColumn Totals (Total Predictions per Class):")
    print(col_totals.to_string())

    # Save to research/PHASE4_3_ROUTER_CONFUSION_MATRIX.csv
    # Also save with margins (Row_Total and Col_Total)
    df_cm_save = df_cm.copy()
    # Add bottom row for column totals
    df_cm_save.loc["Column_Total"] = col_totals
    df_cm_save.to_csv("research/PHASE4_3_ROUTER_CONFUSION_MATRIX.csv")
    print("\nSaved exact confusion matrix to research/PHASE4_3_ROUTER_CONFUSION_MATRIX.csv")

    acc = accuracy_score(supp_true, hybrid_preds)
    wf1 = f1_score(supp_true, hybrid_preds, average="weighted")
    mf1_7 = f1_score(supp_true, hybrid_preds, labels=classes, average="macro", zero_division=0)
    
    # Active classes
    active_labels = np.unique(np.concatenate([supp_true, hybrid_preds]))
    mf1_active = f1_score(supp_true, hybrid_preds, labels=active_labels, average="macro", zero_division=0)

    p, r, f, s = precision_recall_fscore_support(supp_true, hybrid_preds, labels=classes, zero_division=0)

    print("\n" + "=" * 60)
    print("RECALCULATED METRICS:")
    print("=" * 60)
    print(f"Accuracy:                    {acc * 100:.2f}% ({accuracy_score(supp_true, hybrid_preds, normalize=False)} / {len(supp_true)})")
    print(f"Weighted F1:                 {wf1 * 100:.2f}%")
    print(f"Macro F1 (All 7 Classes):    {mf1_7 * 100:.2f}%")
    print(f"Macro F1 (Active Classes):   {mf1_active * 100:.2f}% (Classes: {list(active_labels)})")
    
    print("\nPer-Class Detailed Report:")
    for i, c in enumerate(classes):
        print(f"  {c:<28}: Precision={p[i]:.4f}, Recall={r[i]:.4f}, F1={f[i]:.4f}, Support={s[i]}")

    print("\nMisclassified samples:")
    for i in range(len(supp_true)):
        t = supp_true[i]
        pr = hybrid_preds[i]
        if t != pr:
            print(f"  Sample {i:2d}: True={t:<25} | Pred={pr:<25} | Query=\"{supp_texts[i]}\"")

if __name__ == "__main__":
    main()
