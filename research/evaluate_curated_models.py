"""
Evaluate Models Trained on Curated Dataset
Compares:
1. Original Baseline R1
2. Original MiniLM Champion
3. Original Calibrated Hybrid (alpha=0.50)
4. Curated LinearSVC
5. Curated MiniLM Head
6. Curated Optimized Hybrid
Strict evaluation on:
- In-distribution Validation (N=56)
- Held-out Supported Test Queries (N=62)
- Held-out Unsupported Test Queries (N=38)
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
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
    print("=" * 90)
    print("SATQUERY AI - COMPREHENSIVE ROUTER OPTIMIZATION & EVALUATION")
    print("=" * 90)

    # 1. Load Data
    df_curated = pd.read_csv("research/starter_queries_curated.csv")
    curated_train = df_curated[df_curated["split"] == "train"].reset_index(drop=True)
    val_df = df_curated[df_curated["split"] == "val"].reset_index(drop=True)

    X_train_curated_text = curated_train["query"].tolist()
    y_train_curated = np.array(curated_train["task"].tolist(), dtype=str)

    X_val_text = val_df["query"].tolist()
    y_val = np.array(val_df["task"].tolist(), dtype=str)

    with open("data/benchmark_n200_catalog.json") as f:
        catalog = json.load(f)
    test_scenarios = [s for s in catalog["scenarios"] if s.get("split") == "test"]
    supp_scenarios = [s for s in test_scenarios if s.get("is_supported")]
    unsupp_scenarios = [s for s in test_scenarios if not s.get("is_supported")]

    supp_texts = [s["query"] for s in supp_scenarios]
    supp_labels = [s["expected_task"] for s in supp_scenarios]
    unsupp_texts = [s["query"] for s in unsupp_scenarios]

    # Load MiniLM backbone
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    X_train_emb = get_minilm_embeddings(X_train_curated_text, encoder, tokenizer)
    X_val_emb = get_minilm_embeddings(X_val_text, encoder, tokenizer)
    supp_emb = get_minilm_embeddings(supp_texts, encoder, tokenizer)
    unsupp_emb = get_minilm_embeddings(unsupp_texts, encoder, tokenizer)

    # 2. Baseline models
    r1_orig = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_orig = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    classes = r1_orig.classes_

    # 3. Train Curated LinearSVC
    print("\nFitting Curated LinearSVC with Platt Calibration...")
    curated_r1 = Pipeline([
        ("features", FeatureUnion([
            ("char", TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", min_df=1, sublinear_tf=True)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), analyzer="word", min_df=1, sublinear_tf=True))
        ])),
        ("clf", CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42, dual=False, max_iter=3000),
            method="sigmoid",
            cv=5
        ))
    ])
    curated_r1.fit(X_train_curated_text, y_train_curated)

    # 4. Train Curated MiniLM Head
    print("Fitting Curated MiniLM Head (LinearSVC C=2.0, balanced, cv=5, sigmoid)...")
    curated_minilm_head = CalibratedClassifierCV(
        estimator=LinearSVC(C=2.0, class_weight="balanced", random_state=42, dual=False, max_iter=3000),
        method="sigmoid",
        cv=5
    )
    curated_minilm_head.fit(X_train_emb, y_train_curated)

    # Probabilities
    # Baselines
    r1_orig_val_p = r1_orig.predict_proba(X_val_text)
    r1_orig_supp_p = r1_orig.predict_proba(supp_texts)
    r1_orig_unsupp_p = r1_orig.predict_proba(unsupp_texts)

    minilm_orig_val_p = minilm_orig.predict_proba(X_val_emb)
    minilm_orig_supp_p = minilm_orig.predict_proba(supp_emb)
    minilm_orig_unsupp_p = minilm_orig.predict_proba(unsupp_emb)

    hybrid_orig_val_p = 0.50 * r1_orig_val_p + 0.50 * minilm_orig_val_p
    hybrid_orig_supp_p = 0.50 * r1_orig_supp_p + 0.50 * minilm_orig_supp_p
    hybrid_orig_unsupp_p = 0.50 * r1_orig_unsupp_p + 0.50 * minilm_orig_unsupp_p

    # Curated models
    cur_r1_val_p = curated_r1.predict_proba(X_val_text)
    cur_r1_supp_p = curated_r1.predict_proba(supp_texts)
    cur_r1_unsupp_p = curated_r1.predict_proba(unsupp_texts)

    cur_m_val_p = curated_minilm_head.predict_proba(X_val_emb)
    cur_m_supp_p = curated_minilm_head.predict_proba(supp_emb)
    cur_m_unsupp_p = curated_minilm_head.predict_proba(unsupp_emb)

    # Check alpha for curated hybrid on validation
    print("\nAlpha sweep for Curated Hybrid on Validation Set (N=56):")
    best_cur_a = 0.15
    best_cur_val_acc = 0.0
    for a in np.linspace(0.0, 1.0, 21):
        p_val = a * cur_r1_val_p + (1.0 - a) * cur_m_val_p
        preds = classes[np.argmax(p_val, axis=1)]
        acc = accuracy_score(y_val, preds)
        mf1 = f1_score(y_val, preds, average="macro")
        if acc > best_cur_val_acc:
            best_cur_val_acc = acc
            best_cur_a = round(a, 2)
        print(f"  alpha={a:4.2f}: Val Acc={acc*100:5.2f}%, Val Macro F1={mf1*100:5.2f}%")

    print(f"\nOptimal Alpha selected on Validation Set: {best_cur_a} (Val Acc: {best_cur_val_acc*100:.2f}%)")

    cur_hyb_val_p = best_cur_a * cur_r1_val_p + (1.0 - best_cur_a) * cur_m_val_p
    cur_hyb_supp_p = best_cur_a * cur_r1_supp_p + (1.0 - best_cur_a) * cur_m_supp_p
    cur_hyb_unsupp_p = best_cur_a * cur_r1_unsupp_p + (1.0 - best_cur_a) * cur_m_unsupp_p

    # Models dictionary
    all_models = {
        "1. Baseline R1 (LinearSVC TF-IDF)": (r1_orig_val_p, r1_orig_supp_p, r1_orig_unsupp_p),
        "2. Original MiniLM Champion Head": (minilm_orig_val_p, minilm_orig_supp_p, minilm_orig_unsupp_p),
        "3. Phase 4.1 Hybrid (alpha=0.50)": (hybrid_orig_val_p, hybrid_orig_supp_p, hybrid_orig_unsupp_p),
        "4. Curated LinearSVC (Platt cv=5)": (cur_r1_val_p, cur_r1_supp_p, cur_r1_unsupp_p),
        "5. Curated MiniLM Head (C=2 cv=5)": (cur_m_val_p, cur_m_supp_p, cur_m_unsupp_p),
        f"6. Curated Hybrid (alpha={best_cur_a})": (cur_hyb_val_p, cur_hyb_supp_p, cur_hyb_unsupp_p)
    }

    results = []
    print("\n" + "=" * 110)
    print(f"{'Model Configuration':<36} | {'Val Acc':<8} | {'Supp Acc':<9} | {'Supp WF1':<9} | {'Supp MF1(7)':<11} | {'Unsupp Rej (<0.45)':<19} | {'Rej (50/10)':<11}")
    print("-" * 110)

    for name, (val_p, supp_p, unsupp_p) in all_models.items():
        v_preds = classes[np.argmax(val_p, axis=1)]
        v_acc = accuracy_score(y_val, v_preds)

        s_preds = classes[np.argmax(supp_p, axis=1)]
        s_acc = accuracy_score(supp_labels, s_preds)
        s_wf1 = f1_score(supp_labels, s_preds, average="weighted")
        s_mf1_7 = f1_score(supp_labels, s_preds, labels=classes, average="macro", zero_division=0)

        u_top = unsupp_p.max(axis=1)
        u_sort = np.sort(unsupp_p, axis=1)
        u_mar = u_sort[:, -1] - u_sort[:, -2]

        rej_45 = (u_top < 0.45).mean() * 100.0
        rej_50_10 = ((u_top < 0.50) | (u_mar < 0.10)).mean() * 100.0

        results.append({
            "model": name,
            "val_acc": round(v_acc * 100, 2),
            "supp_acc": round(s_acc * 100, 2),
            "supp_wf1": round(s_wf1 * 100, 2),
            "supp_mf1_7": round(s_mf1_7 * 100, 2),
            "rej_45": round(rej_45, 2),
            "rej_50_10": round(rej_50_10, 2)
        })

        print(f"{name:<36} | {v_acc*100:6.2f}% | {s_acc*100:7.2f}% | {s_wf1*100:7.2f}% | {s_mf1_7*100:9.2f}% | {rej_45:17.2f}% | {rej_50_10:9.2f}%")

    print("=" * 110)

    # Save summary dataframe
    df_res = pd.DataFrame(results)
    df_res.to_csv("research/curated_models_benchmark_comparison.csv", index=False)

    # Save best models
    os.makedirs("research/models/router_optimized", exist_ok=True)
    joblib.dump(curated_r1, "research/models/router_optimized/R1_LinearSVC_Curated.joblib")
    joblib.dump(curated_minilm_head, "research/models/router_optimized/R_MiniLM_Classifier_Head_Curated.joblib")
    print("\nSaved checkpoints to research/models/router_optimized/")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()

