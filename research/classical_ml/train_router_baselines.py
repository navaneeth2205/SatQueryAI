"""
SatQuery AI — Research Phase 1: Missing Classical ML Baselines for Task Intent Router
Evaluates:
- Existing: R0 (Logistic Regression), R1 (Calibrated LinearSVC Champion), R2 (ComplementNB), R3 (SGD ElasticNet)
- Missing:
  1. Decision Tree (TF-IDF + DecisionTreeClassifier)
  2. K-Nearest Neighbours (TF-IDF + KNeighborsClassifier with cosine metric)
  3. Random Forest (TF-IDF + RandomForestClassifier)

Evaluation Protocol:
- Stratified 5-Fold Cross Validation on Train split (109 samples)
- Final validation on held-out Val split (56 samples)
- Measures: Macro F1, Accuracy, Precision, Recall, Per-class breakdown, Latency (ms), and Memory.
"""

import os
import sys
import json
import time
import psutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, classification_report

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "research" / "classical_ml"
MODELS_DIR = ARTIFACTS_DIR / "models" / "router"
PRED_DIR = ARTIFACTS_DIR / "predictions" / "router"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

for d in [MODELS_DIR, PRED_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_memory_mb():
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def main():
    print("=" * 80)
    print("SATQUERY AI — PHASE 1: TASK ROUTER CLASSICAL BASELINES")
    print("=" * 80)

    # 1. Load Data
    queries_path = DATA_DIR / "starter_queries.csv"
    df = pd.read_csv(queries_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    X_train = train_df["query"].tolist()
    y_train = train_df["task"].tolist()
    X_val = val_df["query"].tolist()
    y_val = val_df["task"].tolist()

    labels = sorted(list(set(y_train + y_val)))
    print(f"Data: Train={len(X_train)} queries, Val={len(X_val)} queries. Classes={len(labels)}")

    # Load existing candidate summary
    summary_path = REPO_ROOT / "artifacts" / "v2_candidates" / "router" / "router_candidates_summary.json"
    existing_summary = {}
    if summary_path.exists():
        with open(summary_path, "r") as f:
            existing_summary = json.load(f).get("all_results", {})

    models_to_evaluate = {
        "Router_DecisionTree": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1500, sublinear_tf=True)),
            ("clf", DecisionTreeClassifier(max_depth=10, min_samples_split=4, min_samples_leaf=2, random_state=42))
        ]),
        "Router_KNN": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1500, sublinear_tf=True)),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance", metric="cosine"))
        ]),
        "Router_RandomForest": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1500, sublinear_tf=True)),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=2, random_state=42, n_jobs=-1))
        ])
    }

    results = {}

    # Copy over audited existing results for side-by-side comparison
    for k, v in existing_summary.items():
        results[k] = v

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipeline in models_to_evaluate.items():
        print(f"\nEvaluating {name}...")

        # 5-Fold Cross Validation on Train Split
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1_macro")
        cv_macro_f1 = float(np.mean(cv_scores))

        # Fit on full Train Split
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_duration = time.time() - t0

        # Predict on Val Split
        t0_inf = time.time()
        val_preds = pipeline.predict(X_val)
        val_inf_duration = time.time() - t0_inf
        latency_ms = (val_inf_duration / len(X_val)) * 1000

        val_acc = accuracy_score(y_val, val_preds)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        val_weighted_f1 = f1_score(y_val, val_preds, average="weighted", zero_division=0)

        per_class_f1 = f1_score(y_val, val_preds, average=None, labels=labels, zero_division=0)
        per_class_metrics = {labels[i]: round(float(per_class_f1[i]), 4) for i in range(len(labels))}

        # Predict on Train to measure full fit
        full_preds = pipeline.predict(X_train)
        full_acc = accuracy_score(y_train, full_preds)
        full_macro_f1 = f1_score(y_train, full_preds, average="macro", zero_division=0)

        # Save model and predictions
        joblib.dump(pipeline, MODELS_DIR / f"{name}.joblib")
        np.save(PRED_DIR / f"{name}_val_preds.npy", np.array(val_preds))

        results[name] = {
            "cv_5fold_macro_f1": round(cv_macro_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_weighted_f1": round(val_weighted_f1, 4),
            "full_accuracy": round(full_acc, 4),
            "full_macro_f1": round(full_macro_f1, 4),
            "duration_sec": round(fit_duration, 4),
            "latency_ms_per_query": round(latency_ms, 3),
            "peak_ram_mb": get_memory_mb(),
            "per_class_val_f1": per_class_metrics
        }

        print(f"  {name} — 5-Fold CV F1: {cv_macro_f1:.4f} | Val Macro F1: {val_macro_f1:.4f} | Val Acc: {val_acc:.4f} | Latency: {latency_ms:.3f} ms")

    with open(METRICS_DIR / "router_classical_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nRouter classical baselines evaluated and saved to metrics/router_classical_comparison.json.")


if __name__ == "__main__":
    main()
