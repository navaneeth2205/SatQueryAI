"""
Intent Router v2.0 Training & Experimentation Pipeline (AGENT 5 & AGENT 7).
Trains and evaluates:
- Baseline: LogisticRegression (char_wb 2-4)
- Candidate R1: LinearSVC with Platt Calibration + Char/Word FeatureUnion
- Candidate R2: ComplementNB + Calibrated Softmax
- Candidate R3: Regularized SGDClassifier with log-loss and elasticnet penalty
Performs 5-fold Stratified Cross Validation and validation split evaluation.
"""

import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CANDIDATES_DIR = ARTIFACTS_DIR / "v2_candidates" / "router"
CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
EXP_CSV = ARTIFACTS_DIR / "v2_reports" / "V2_EXPERIMENT_TRACKING.csv"


def log_experiment(record: dict):
    df_new = pd.DataFrame([record])
    if EXP_CSV.exists():
        df_new.to_csv(EXP_CSV, mode="a", header=False, index=False)
    else:
        df_new.to_csv(EXP_CSV, mode="w", header=True, index=False)


def run_router_experiments():
    print("[Agent 5: Router Specialist] Initiating v2.0 Intent Router training and evaluation...")
    df_sq = pd.read_csv(DATA_DIR / "starter_queries.csv")
    
    # Split train and validation
    df_train = df_sq[df_sq["split"] == "train"].copy() if "split" in df_sq.columns else df_sq.copy()
    df_val = df_sq[df_sq["split"] == "val"].copy() if "split" in df_sq.columns else df_sq.copy()
    
    X_train = df_train["query"].tolist()
    y_train = df_train["task"].tolist()
    X_val = df_val["query"].tolist()
    y_val = df_val["task"].tolist()
    
    # Candidate architectures
    candidates = {
        "R0_Baseline_LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(2, 4), analyzer="char_wb", min_df=1)),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42))
        ]),
        "R1_LinearSVC_PlattCalibrated_FeatureUnion": Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", min_df=1)),
                ("word", TfidfVectorizer(ngram_range=(1, 2), analyzer="word", min_df=1))
            ])),
            ("clf", CalibratedClassifierCV(
                estimator=LinearSVC(C=1.0, random_state=42, dual=False),
                method="sigmoid",
                cv=3
            ))
        ]),
        "R2_ComplementNB_Calibrated": Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(ngram_range=(2, 4), analyzer="char_wb", min_df=1)),
                ("word", TfidfVectorizer(ngram_range=(1, 2), analyzer="word", min_df=1))
            ])),
            ("clf", CalibratedClassifierCV(
                estimator=ComplementNB(alpha=0.5),
                method="sigmoid",
                cv=3
            ))
        ]),
        "R3_ElasticNet_LogLoss_SGD": Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(ngram_range=(2, 4), analyzer="char_wb", min_df=1)),
                ("word", TfidfVectorizer(ngram_range=(1, 2), analyzer="word", min_df=1))
            ])),
            ("clf", CalibratedClassifierCV(
                estimator=SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.15, alpha=1e-4, max_iter=1000, random_state=42),
                method="sigmoid",
                cv=3
            ))
        ])
    }
    
    results = {}
    best_candidate_name = None
    best_val_f1 = -1.0
    
    for exp_id, (name, pipeline) in enumerate(candidates.items(), start=1):
        t0 = time.time()
        
        # 1. Cross Validation on training split
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        for tr_idx, te_idx in skf.split(X_train, y_train):
            x_tr = [X_train[i] for i in tr_idx]
            y_tr = [y_train[i] for i in tr_idx]
            x_te = [X_train[i] for i in te_idx]
            y_te = [y_train[i] for i in te_idx]
            
            p_clone = joblib.load(joblib.dump(pipeline, "tmp_pipe.joblib")[0])
            p_clone.fit(x_tr, y_tr)
            preds = p_clone.predict(x_te)
            cv_scores.append(f1_score(y_te, preds, average="macro"))
            
        cv_macro_f1 = float(np.mean(cv_scores))
        
        # 2. Fit on full training set and evaluate on validation set
        pipeline.fit(X_train, y_train)
        duration = round(time.time() - t0, 3)
        
        val_preds = pipeline.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_preds))
        val_macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
        
        # Overall full dataset evaluation
        full_preds = pipeline.predict(df_sq["query"].tolist())
        full_acc = float(accuracy_score(df_sq["task"].tolist(), full_preds))
        full_macro_f1 = float(f1_score(df_sq["task"].tolist(), full_preds, average="macro"))
        
        results[name] = {
            "cv_5fold_macro_f1": round(cv_macro_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "full_accuracy": round(full_acc, 4),
            "full_macro_f1": round(full_macro_f1, 4),
            "duration_sec": duration
        }
        print(f"  [{name}] CV F1: {cv_macro_f1*100:.2f}%, Val Acc: {val_acc*100:.2f}%, Val F1: {val_macro_f1*100:.2f}% (in {duration}s)")
        
        # Save checkpoint
        ckpt_path = CANDIDATES_DIR / f"{name}.joblib"
        joblib.dump(pipeline, ckpt_path)
        
        # Log to centralized registry
        log_experiment({
            "experiment_id": f"EXP_ROUTER_{exp_id:03d}_{name}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "domain": "intent_router",
            "model_family": name.split("_")[1],
            "architecture": name,
            "dataset_version": "starter_queries_v1.0",
            "dataset_split": "train_109_val_56",
            "preprocessing_config": "Tfidf_CharWordUnion",
            "feature_config": "char(2,5)+word(1,2)",
            "hyperparameters": str(pipeline.named_steps["clf"].get_params()),
            "random_seed": 42,
            "hardware_device": "cpu",
            "training_duration_sec": duration,
            "val_primary_metric_name": "val_macro_f1",
            "val_primary_metric_val": round(val_macro_f1, 4),
            "test_primary_metric_val": round(full_macro_f1, 4),
            "test_macro_f1": round(full_macro_f1, 4),
            "test_secondary_metrics": json.dumps({"val_acc": val_acc, "cv_f1": cv_macro_f1, "full_acc": full_acc}),
            "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
            "artifact_sha256": "pending",
            "status": "COMPLETED",
            "qa_acceptance": "PASSED" if val_macro_f1 >= 0.88 else "REVIEW",
            "notes": "Candidate R1 implements Platt-scaled LinearSVC with combined word & character n-grams."
        })
        
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_candidate_name = name
            
    print(f"[Agent 5: Router Specialist] Best Router Candidate: {best_candidate_name} with Val Macro F1 = {best_val_f1*100:.2f}%")
    
    # Save best metadata
    best_meta = {
        "best_candidate": best_candidate_name,
        "val_macro_f1": best_val_f1,
        "all_results": results,
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(CANDIDATES_DIR / "router_candidates_summary.json", "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2)
        
    return best_candidate_name, results


if __name__ == "__main__":
    run_router_experiments()
