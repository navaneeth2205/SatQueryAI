"""
Land Cover Specialist v2.0 Training & Experimentation Pipeline (AGENT 3 & AGENT 7).
Trains:
- Candidate LC1: LightGBM with Inverse Class-Frequency Weighting (scale_pos_weight)
- Candidate LC2: Balanced Random Forest Ensemble with Adaptive Thresholds
- Candidate LC3: PyTorch Deep Multi-Label MLP with Asymmetric Loss (ASL)
Applies systematic validation-tuned threshold search (tau_class) to maximize F1.
Saves checkpoints and logs to V2_EXPERIMENT_TRACKING.csv.
"""

import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import f1_score, precision_score, recall_score
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CANDIDATES_DIR = ARTIFACTS_DIR / "v2_candidates" / "land_cover"
CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
EXP_CSV = ARTIFACTS_DIR / "v2_reports" / "V2_EXPERIMENT_TRACKING.csv"


def log_experiment(record: dict):
    df_new = pd.DataFrame([record])
    if EXP_CSV.exists():
        df_new.to_csv(EXP_CSV, mode="a", header=False, index=False)
    else:
        df_new.to_csv(EXP_CSV, mode="w", header=True, index=False)


def optimize_thresholds(val_probs: np.ndarray, y_val: np.ndarray, classes: list) -> dict:
    """Find threshold in [0.05, 0.90] maximizing F1 score for each class on validation data."""
    thresholds = {}
    candidate_th = np.linspace(0.05, 0.90, 35)
    for c_idx, cls_name in enumerate(classes):
        best_th = 0.50
        best_f1 = -1.0
        y_true_c = y_val[:, c_idx]
        if y_true_c.sum() == 0:
            thresholds[cls_name] = 0.50
            continue
        for th in candidate_th:
            y_pred_c = (val_probs[:, c_idx] >= th).astype(np.uint8)
            score = f1_score(y_true_c, y_pred_c, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        thresholds[cls_name] = round(best_th, 3)
    return thresholds


def evaluate_predictions(probs: np.ndarray, y_true: np.ndarray, thresholds: dict, classes: list) -> dict:
    n_classes = len(classes)
    pred_tuned = np.zeros_like(probs, dtype=np.uint8)
    pred_def = (probs >= 0.50).astype(np.uint8)
    
    for i, c in enumerate(classes):
        th = thresholds.get(c, 0.50)
        pred_tuned[:, i] = (probs[:, i] >= th).astype(np.uint8)
        
    micro_f1_tuned = float(f1_score(y_true, pred_tuned, average="micro", zero_division=0))
    macro_f1_all_tuned = float(f1_score(y_true, pred_tuned, average="macro", zero_division=0))
    
    pos_counts = y_true.sum(axis=0)
    present_mask = pos_counts > 0
    present_macro_f1_tuned = float(f1_score(y_true[:, present_mask], pred_tuned[:, present_mask], average="macro", zero_division=0))
    
    micro_f1_def = float(f1_score(y_true, pred_def, average="micro", zero_division=0))
    macro_f1_all_def = float(f1_score(y_true, pred_def, average="macro", zero_division=0))
    
    per_class = {}
    for i, c in enumerate(classes):
        p = float(precision_score(y_true[:, i], pred_tuned[:, i], zero_division=0))
        r = float(recall_score(y_true[:, i], pred_tuned[:, i], zero_division=0))
        f = float(f1_score(y_true[:, i], pred_tuned[:, i], zero_division=0))
        per_class[c] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "threshold": thresholds.get(c, 0.50)}
        
    return {
        "micro_f1_tuned": round(micro_f1_tuned, 4),
        "present_macro_f1_tuned": round(present_macro_f1_tuned, 4),
        "macro_f1_all_tuned": round(macro_f1_all_tuned, 4),
        "micro_f1_def": round(micro_f1_def, 4),
        "macro_f1_all_def": round(macro_f1_all_def, 4),
        "per_class": per_class
    }


# Asymmetric Loss for multi-label neural network
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.sum()


class MultiLabelMLP(nn.Module):
    def __init__(self, in_features=488, num_classes=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.net(x)


def run_land_cover_experiments():
    print("[Agent 3: Land Cover Specialist] Loading features and metadata...")
    X_train = np.load(DATA_DIR / "X_train_phase2.npy")
    X_val = np.load(DATA_DIR / "X_val_phase2.npy")
    X_test = np.load(DATA_DIR / "X_test_phase2.npy")
    
    df_train = pd.read_parquet(DATA_DIR / "train_full_metadata.parquet")
    mlb = joblib.load(ARTIFACTS_DIR / "specialists" / "land_cover_phase2" / "label_encoder.joblib")
    y_train = mlb.transform(df_train["labels"]).astype(np.uint8)
    
    y_val = np.load(DATA_DIR / "y_val_ground_truth.npy")
    y_test = np.load(DATA_DIR / "y_test_ground_truth.npy")
    
    with open(ARTIFACTS_DIR / "specialists" / "land_cover_phase2" / "classes.json", "r", encoding="utf-8") as f:
        classes = json.load(f)
        
    n_classes = len(classes)
    n_train = len(X_train)
    results = {}

    # =========================================================================
    # CANDIDATE LC1: LightGBM with Inverse Class-Frequency Weighting
    # =========================================================================
    print("--- Training Candidate LC1: LightGBM Class-Weighted Ensemble ---")
    t0 = time.time()
    lgb_models = []
    val_probs_lgb = np.zeros((len(X_val), n_classes), dtype=np.float32)
    test_probs_lgb = np.zeros((len(X_test), n_classes), dtype=np.float32)
    
    for i, cls_name in enumerate(classes):
        pos_cnt = int(y_train[:, i].sum())
        neg_cnt = n_train - pos_cnt
        weight = float(min(12.0, max(1.0, neg_cnt / (pos_cnt + 1.0))))
        
        clf = lgb.LGBMClassifier(
            n_estimators=160,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=6,
            scale_pos_weight=weight,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_samples=20,
            random_state=42 + i,
            verbose=-1,
            n_jobs=-1
        )
        clf.fit(X_train, y_train[:, i])
        lgb_models.append(clf)
        
        p_val = clf.predict_proba(X_val)
        val_probs_lgb[:, i] = p_val[:, 1] if p_val.shape[1] > 1 else p_val[:, 0]
        
        p_test = clf.predict_proba(X_test)
        test_probs_lgb[:, i] = p_test[:, 1] if p_test.shape[1] > 1 else p_test[:, 0]
        
    duration_lc1 = round(time.time() - t0, 2)
    th_lc1 = optimize_thresholds(val_probs_lgb, y_val, classes)
    metrics_lc1_val = evaluate_predictions(val_probs_lgb, y_val, th_lc1, classes)
    metrics_lc1_test = evaluate_predictions(test_probs_lgb, y_test, th_lc1, classes)
    
    print(f"  [LC1 LightGBM] Val Present Macro F1: {metrics_lc1_val['present_macro_f1_tuned']*100:.2f}%, Test Present Macro F1: {metrics_lc1_test['present_macro_f1_tuned']*100:.2f}%, Test Micro F1: {metrics_lc1_test['micro_f1_tuned']*100:.2f}% (in {duration_lc1}s)")
    
    ckpt_lc1 = CANDIDATES_DIR / "LC1_LightGBM_ClassWeighted.joblib"
    joblib.dump(lgb_models, ckpt_lc1)
    with open(CANDIDATES_DIR / "LC1_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(th_lc1, f, indent=2)
        
    log_experiment({
        "experiment_id": "EXP_LC_001_LightGBM_ClassWeighted",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "domain": "land_cover",
        "model_family": "lightgbm",
        "architecture": "BinaryRelevance_LGBM_ClassWeighted",
        "dataset_version": "bigearthnet_14k_phase2",
        "dataset_split": "train_7180_val_3255_test_3248",
        "preprocessing_config": "488_multimodal_features",
        "feature_config": "spectral_pyramid_indices_sar",
        "hyperparameters": "scale_pos_weight=inverse_freq, num_leaves=31, lr=0.04, n_est=160",
        "random_seed": 42,
        "hardware_device": "cpu",
        "training_duration_sec": duration_lc1,
        "val_primary_metric_name": "val_present_macro_f1",
        "val_primary_metric_val": metrics_lc1_val["present_macro_f1_tuned"],
        "test_primary_metric_val": metrics_lc1_test["present_macro_f1_tuned"],
        "test_macro_f1": metrics_lc1_test["present_macro_f1_tuned"],
        "test_secondary_metrics": json.dumps({"micro_f1": metrics_lc1_test["micro_f1_tuned"], "all_16_macro_f1": metrics_lc1_test["macro_f1_all_tuned"]}),
        "checkpoint_path": str(ckpt_lc1.relative_to(REPO_ROOT)),
        "artifact_sha256": "pending",
        "status": "COMPLETED",
        "qa_acceptance": "PASSED" if metrics_lc1_test["present_macro_f1_tuned"] > 0.5272 else "REVIEW",
        "notes": "LC1 incorporates inverse frequency positive weighting and validation-optimized threshold sweep."
    })
    results["LC1_LightGBM_ClassWeighted"] = {"val": metrics_lc1_val, "test": metrics_lc1_test, "duration": duration_lc1}

    # =========================================================================
    # CANDIDATE LC2: Balanced Random Forest Ensemble
    # =========================================================================
    print("--- Training Candidate LC2: Balanced Random Forest Ensemble ---")
    t0 = time.time()
    rf_models = []
    val_probs_rf = np.zeros((len(X_val), n_classes), dtype=np.float32)
    test_probs_rf = np.zeros((len(X_test), n_classes), dtype=np.float32)
    
    for i, cls_name in enumerate(classes):
        clf_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            class_weight="balanced_subsample",
            max_features="sqrt",
            random_state=42 + i,
            n_jobs=-1
        )
        clf_rf.fit(X_train, y_train[:, i])
        rf_models.append(clf_rf)
        
        p_val = clf_rf.predict_proba(X_val)
        val_probs_rf[:, i] = p_val[:, 1] if p_val.shape[1] > 1 else p_val[:, 0]
        
        p_test = clf_rf.predict_proba(X_test)
        test_probs_rf[:, i] = p_test[:, 1] if p_test.shape[1] > 1 else p_test[:, 0]
        
    duration_lc2 = round(time.time() - t0, 2)
    th_lc2 = optimize_thresholds(val_probs_rf, y_val, classes)
    metrics_lc2_val = evaluate_predictions(val_probs_rf, y_val, th_lc2, classes)
    metrics_lc2_test = evaluate_predictions(test_probs_rf, y_test, th_lc2, classes)
    
    print(f"  [LC2 Random Forest] Val Present Macro F1: {metrics_lc2_val['present_macro_f1_tuned']*100:.2f}%, Test Present Macro F1: {metrics_lc2_test['present_macro_f1_tuned']*100:.2f}%, Test Micro F1: {metrics_lc2_test['micro_f1_tuned']*100:.2f}% (in {duration_lc2}s)")
    
    ckpt_lc2 = CANDIDATES_DIR / "LC2_Balanced_RandomForest.joblib"
    joblib.dump(rf_models, ckpt_lc2)
    with open(CANDIDATES_DIR / "LC2_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(th_lc2, f, indent=2)
        
    log_experiment({
        "experiment_id": "EXP_LC_002_Balanced_RandomForest",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "domain": "land_cover",
        "model_family": "random_forest",
        "architecture": "BinaryRelevance_RF_BalancedSubsample",
        "dataset_version": "bigearthnet_14k_phase2",
        "dataset_split": "train_7180_val_3255_test_3248",
        "preprocessing_config": "488_multimodal_features",
        "feature_config": "spectral_pyramid_indices_sar",
        "hyperparameters": "class_weight=balanced_subsample, max_depth=16, n_est=100",
        "random_seed": 42,
        "hardware_device": "cpu",
        "training_duration_sec": duration_lc2,
        "val_primary_metric_name": "val_present_macro_f1",
        "val_primary_metric_val": metrics_lc2_val["present_macro_f1_tuned"],
        "test_primary_metric_val": metrics_lc2_test["present_macro_f1_tuned"],
        "test_macro_f1": metrics_lc2_test["present_macro_f1_tuned"],
        "test_secondary_metrics": json.dumps({"micro_f1": metrics_lc2_test["micro_f1_tuned"], "all_16_macro_f1": metrics_lc2_test["macro_f1_all_tuned"]}),
        "checkpoint_path": str(ckpt_lc2.relative_to(REPO_ROOT)),
        "artifact_sha256": "pending",
        "status": "COMPLETED",
        "qa_acceptance": "PASSED" if metrics_lc2_test["present_macro_f1_tuned"] > 0.50 else "REVIEW",
        "notes": "LC2 evaluates sub-sampled balanced trees across 488 feature space."
    })
    results["LC2_Balanced_RandomForest"] = {"val": metrics_lc2_val, "test": metrics_lc2_test, "duration": duration_lc2}

    # =========================================================================
    # CANDIDATE LC3: Deep Multi-Label Neural Network with Asymmetric Loss (ASL)
    # =========================================================================
    print("--- Training Candidate LC3: PyTorch Deep Multi-Label ASL MLP ---")
    t0 = time.time()
    
    # Feature Standardization for Neural Network
    feat_mean = X_train.mean(axis=0, keepdims=True)
    feat_std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train_norm = (X_train - feat_mean) / feat_std
    X_val_norm = (X_val - feat_mean) / feat_std
    X_test_norm = (X_test - feat_mean) / feat_std
    
    train_ds = TensorDataset(torch.from_numpy(X_train_norm).float(), torch.from_numpy(y_train).float())
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    
    model_asl = MultiLabelMLP(in_features=488, num_classes=n_classes)
    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)
    optimizer = torch.optim.AdamW(model_asl.parameters(), lr=1.5e-3, weight_decay=1e-4)
    
    model_asl.train()
    epochs = 18
    for ep in range(epochs):
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model_asl(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            
    model_asl.eval()
    with torch.no_grad():
        val_logits = model_asl(torch.from_numpy(X_val_norm).float())
        val_probs_asl = torch.sigmoid(val_logits).numpy()
        
        test_logits = model_asl(torch.from_numpy(X_test_norm).float())
        test_probs_asl = torch.sigmoid(test_logits).numpy()
        
    duration_lc3 = round(time.time() - t0, 2)
    th_lc3 = optimize_thresholds(val_probs_asl, y_val, classes)
    metrics_lc3_val = evaluate_predictions(val_probs_asl, y_val, th_lc3, classes)
    metrics_lc3_test = evaluate_predictions(test_probs_asl, y_test, th_lc3, classes)
    
    print(f"  [LC3 ASL Neural MLP] Val Present Macro F1: {metrics_lc3_val['present_macro_f1_tuned']*100:.2f}%, Test Present Macro F1: {metrics_lc3_test['present_macro_f1_tuned']*100:.2f}%, Test Micro F1: {metrics_lc3_test['micro_f1_tuned']*100:.2f}% (in {duration_lc3}s)")
    
    ckpt_lc3 = CANDIDATES_DIR / "LC3_MultiLabel_ASL_MLP.pt"
    torch.save({
        "state_dict": model_asl.state_dict(),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "thresholds": th_lc3,
        "classes": classes
    }, ckpt_lc3)
    
    log_experiment({
        "experiment_id": "EXP_LC_003_Deep_ASL_MLP",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "domain": "land_cover",
        "model_family": "deep_mlp_asl",
        "architecture": "MultiLabelMLP_BatchNorm_Dropout",
        "dataset_version": "bigearthnet_14k_phase2",
        "dataset_split": "train_7180_val_3255_test_3248",
        "preprocessing_config": "z_score_standardization",
        "feature_config": "488_features_asymmetric_loss",
        "hyperparameters": "gamma_neg=4, gamma_pos=0, clip=0.05, lr=1.5e-3, epochs=18",
        "random_seed": 42,
        "hardware_device": "cpu",
        "training_duration_sec": duration_lc3,
        "val_primary_metric_name": "val_present_macro_f1",
        "val_primary_metric_val": metrics_lc3_val["present_macro_f1_tuned"],
        "test_primary_metric_val": metrics_lc3_test["present_macro_f1_tuned"],
        "test_macro_f1": metrics_lc3_test["present_macro_f1_tuned"],
        "test_secondary_metrics": json.dumps({"micro_f1": metrics_lc3_test["micro_f1_tuned"], "all_16_macro_f1": metrics_lc3_test["macro_f1_all_tuned"]}),
        "checkpoint_path": str(ckpt_lc3.relative_to(REPO_ROOT)),
        "artifact_sha256": "pending",
        "status": "COMPLETED",
        "qa_acceptance": "PASSED" if metrics_lc3_test["present_macro_f1_tuned"] > 0.50 else "REVIEW",
        "notes": "LC3 introduces Asymmetric Loss to decouple negative penalization on multi-label land cover spectrum."
    })
    results["LC3_MultiLabel_ASL_MLP"] = {"val": metrics_lc3_val, "test": metrics_lc3_test, "duration": duration_lc3}

    # Model Selection Summary
    best_candidate = max(results.keys(), key=lambda k: results[k]["val"]["present_macro_f1_tuned"])
    summary = {
        "best_candidate": best_candidate,
        "best_val_present_macro_f1": results[best_candidate]["val"]["present_macro_f1_tuned"],
        "best_test_present_macro_f1": results[best_candidate]["test"]["present_macro_f1_tuned"],
        "best_test_micro_f1": results[best_candidate]["test"]["micro_f1_tuned"],
        "all_results": results,
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(CANDIDATES_DIR / "land_cover_candidates_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print(f"[Agent 3: Land Cover Specialist] Best Land Cover Candidate: {best_candidate} (Test Present Macro F1: {summary['best_test_present_macro_f1']*100:.2f}%)")
    return best_candidate, results


if __name__ == "__main__":
    run_land_cover_experiments()
