"""
Inspect Supported Test Query Misclassifications
Analyzes errors for R1, MiniLM, and Hybrid on the 62 supported test queries.
"""

import json
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

def get_minilm_embeddings(texts, encoder, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def main():
    with open("data/benchmark_n200_catalog.json") as f:
        catalog = json.load(f)
    test_scenarios = [s for s in catalog["scenarios"] if s.get("split") == "test"]
    supp = [s for s in test_scenarios if s.get("is_supported")]

    r1 = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_head = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    classes = r1.classes_
    texts = [s["query"] for s in supp]
    expected = [s["expected_task"] for s in supp]

    r1_p = r1.predict_proba(texts)
    emb = get_minilm_embeddings(texts, encoder, tokenizer)
    m_p = minilm_head.predict_proba(emb)
    h_p = 0.5 * r1_p + 0.5 * m_p

    r1_preds = classes[np.argmax(r1_p, axis=1)]
    m_preds = classes[np.argmax(m_p, axis=1)]
    h_preds = classes[np.argmax(h_p, axis=1)]

    print(f"Total supported test queries: {len(supp)}")
    print(f"R1 Correct:     {(r1_preds == expected).sum()} / 62")
    print(f"MiniLM Correct: {(m_preds == expected).sum()} / 62")
    print(f"Hybrid Correct: {(h_preds == expected).sum()} / 62")

    records = []
    for i, s in enumerate(supp):
        exp = expected[i]
        r1_c = r1_preds[i]
        m_c = m_preds[i]
        h_c = h_preds[i]
        
        is_r1_err = (r1_c != exp)
        is_m_err = (m_c != exp)
        is_h_err = (h_c != exp)
        
        if is_r1_err or is_m_err or is_h_err:
            records.append({
                "id": s["scenario_id"],
                "cohort": s["cohort"],
                "expected": exp,
                "r1_pred": r1_c,
                "r1_prob": float(r1_p[i].max()),
                "m_pred": m_c,
                "m_prob": float(m_p[i].max()),
                "h_pred": h_c,
                "h_prob": float(h_p[i].max()),
                "query": s["query"]
            })

    df_err = pd.DataFrame(records)
    print(f"\nTotal queries with at least one model error: {len(df_err)}")
    print(df_err.to_string())

    # Save to CSV for inspection
    df_err.to_csv("research/supported_test_error_analysis.csv", index=False)
    print("\nSaved to research/supported_test_error_analysis.csv")

if __name__ == "__main__":
    main()
