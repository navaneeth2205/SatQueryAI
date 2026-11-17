"""
SatQuery AI - Intent Router Systematic Optimization Sweep
Explores:
1. TF-IDF LinearSVC / LogisticRegression hyperparameter optimization on train split (N=109) and val split (N=56)
2. MiniLM Classifier Head optimization (C, penalty, loss, class_weight, calibration)
3. Temperature scaling and Platt calibration optimization
4. Hybrid combination weighting (alpha sweep)
5. Decision threshold and confidence-based rejection optimization
"""

import json
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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
    print("=" * 80)
    print("SATQUERY AI ROUTER HYPERPARAMETER & CALIBRATION OPTIMIZATION")
    print("=" * 80)

    # 1. Load data
    df_starter = pd.read_csv("data/starter_queries.csv")
    train_df = df_starter[df_starter["split"] == "train"].reset_index(drop=True)
    val_df = df_starter[df_starter["split"] == "val"].reset_index(drop=True)

    X_train_text = train_df["query"].tolist()
    y_train = np.array(train_df["task"].tolist(), dtype=str)

    X_val_text = val_df["query"].tolist()
    y_val = np.array(val_df["task"].tolist(), dtype=str)

    print(f"Dataset: Train N={len(train_df)}, Val N={len(val_df)}")

    # Load MiniLM backbone
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    encoder.eval()

    X_train_emb = get_minilm_embeddings(X_train_text, encoder, tokenizer)
    X_val_emb = get_minilm_embeddings(X_val_text, encoder, tokenizer)

    # 2. Sweep on TF-IDF Pipeline
    print("\n--- Sweeping TF-IDF FeatureUnion & LinearSVC / Logistic Configurations ---")
    tfidf_candidates = []
    
    for char_ng in [(2, 4), (2, 5), (3, 5)]:
        for word_ng in [(1, 2), (1, 3)]:
            for C_val in [0.2, 0.5, 1.0, 2.0, 5.0]:
                for cw in [None, "balanced"]:
                    for sublinear in [False, True]:
                        pipe = Pipeline([
                            ("features", FeatureUnion([
                                ("char", TfidfVectorizer(ngram_range=char_ng, analyzer="char_wb", min_df=1, sublinear_tf=sublinear)),
                                ("word", TfidfVectorizer(ngram_range=word_ng, analyzer="word", min_df=1, sublinear_tf=sublinear))
                            ])),
                            ("clf", CalibratedClassifierCV(
                                estimator=LinearSVC(C=C_val, class_weight=cw, random_state=42, dual=False, max_iter=2000),
                                method="sigmoid",
                                cv=3
                            ))
                        ])
                        pipe.fit(X_train_text, y_train)
                        val_preds = pipe.predict(X_val_text)
                        val_acc = accuracy_score(y_val, val_preds)
                        val_mf1 = f1_score(y_val, val_preds, average="macro")
                        tfidf_candidates.append({
                            "char_ng": char_ng,
                            "word_ng": word_ng,
                            "C": C_val,
                            "class_weight": cw,
                            "sublinear_tf": sublinear,
                            "val_acc": val_acc,
                            "val_mf1": val_mf1
                        })

    df_tfidf = pd.DataFrame(tfidf_candidates).sort_values(by=["val_acc", "val_mf1"], ascending=False)
    print("Top 5 TF-IDF Candidates on Validation Set:")
    print(df_tfidf.head(5).to_string(index=False))

    # 3. Sweep on MiniLM Classification Head
    print("\n--- Sweeping MiniLM Dense Head Configurations ---")
    minilm_candidates = []

    # LinearSVC heads
    for C_val in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        for cw in [None, "balanced"]:
            for method in ["sigmoid", "isotonic"]:
                for cv_k in [3, 5]:
                    clf = CalibratedClassifierCV(
                        estimator=LinearSVC(C=C_val, class_weight=cw, random_state=42, dual=False, max_iter=3000),
                        method=method,
                        cv=cv_k
                    )
                    clf.fit(X_train_emb, y_train)
                    val_preds = clf.predict(X_val_emb)
                    val_acc = accuracy_score(y_val, val_preds)
                    val_mf1 = f1_score(y_val, val_preds, average="macro")
                    minilm_candidates.append({
                        "head_family": "LinearSVC",
                        "C": C_val,
                        "class_weight": cw,
                        "calibration": method,
                        "cv": cv_k,
                        "val_acc": val_acc,
                        "val_mf1": val_mf1
                    })

    # Logistic Regression heads
    for C_val in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        for cw in [None, "balanced"]:
            for solver in ["lbfgs", "saga"]:
                clf = LogisticRegression(C=C_val, class_weight=cw, solver=solver, max_iter=2000, random_state=42)
                clf.fit(X_train_emb, y_train)
                val_preds = clf.predict(X_val_emb)
                val_acc = accuracy_score(y_val, val_preds)
                val_mf1 = f1_score(y_val, val_preds, average="macro")
                minilm_candidates.append({
                    "head_family": f"Logistic_{solver}",
                    "C": C_val,
                    "class_weight": cw,
                    "calibration": "softmax_direct",
                    "cv": "none",
                    "val_acc": val_acc,
                    "val_mf1": val_mf1
                })

    df_minilm = pd.DataFrame(minilm_candidates).sort_values(by=["val_acc", "val_mf1"], ascending=False)
    print("Top 10 MiniLM Head Candidates on Validation Set:")
    print(df_minilm.head(10).to_string(index=False))

    # Save sweeps
    df_tfidf.to_csv("research/sweep_tfidf_results.csv", index=False)
    df_minilm.to_csv("research/sweep_minilm_results.csv", index=False)
    print("\nSaved sweep results to research/sweep_tfidf_results.csv and research/sweep_minilm_results.csv")

if __name__ == "__main__":
    main()
