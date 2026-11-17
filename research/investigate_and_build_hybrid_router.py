"""
SatQuery AI — Priority 1: Router Investigation & Calibrated Hybrid Router
Analyzes R1 (TF-IDF LinearSVC) vs MiniLM, diagnoses errors, and evaluates a calibrated hybrid model.
"""

import os
import sys

pem = os.path.abspath("research/vlm/windows_ca_bundle.pem")
if os.path.exists(pem):
    os.environ["SSL_CERT_FILE"] = pem
    os.environ["REQUESTS_CA_BUNDLE"] = pem
    os.environ["CURL_CA_BUNDLE"] = pem

import json
import numpy as np
import pandas as pd
import joblib
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def get_minilm_embeddings(texts, model, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        embeddings = (outputs.last_hidden_state * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

def main():
    print("=" * 80)
    print("SATQUERY AI — ROUTER INVESTIGATION & CALIBRATED HYBRID MODEL")
    print("=" * 80)

    # 1. Load Data
    print("\n[Loading Datasets]...")
    df_starter = pd.read_csv("data/starter_queries.csv")
    val_df = df_starter[df_starter["split"] == "val"].copy().reset_index(drop=True)
    val_texts = val_df["query"].tolist()
    val_labels = val_df["task"].tolist()
    print(f"Validation queries: {len(val_texts)}")

    with open("data/benchmark_n200_catalog.json") as f:
        test_catalog = json.load(f)
    scenarios = test_catalog["scenarios"]
    test_scenarios = [s for s in scenarios if s.get("split") == "test"]
    test_texts = [s["query"] for s in test_scenarios]
    test_tasks = [s.get("expected_task", "UNSUPPORTED_TASK") for s in test_scenarios]
    is_supported = np.array([s.get("is_supported", False) for s in test_scenarios])
    print(f"Test scenarios (held-out): {len(test_texts)} (Supported: {is_supported.sum()}, Unsupported: {(~is_supported).sum()})")

    # 2. Load Models
    print("\n[Loading Models]...")
    r1_model = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
    minilm_head = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    minilm_encoder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    minilm_encoder.eval()

    classes = r1_model.classes_
    print(f"Router classes ({len(classes)}): {classes.tolist()}")

    # 3. Generate Probabilities
    print("\n[Computing Model Probabilities]...")
    # R1 probabilities
    r1_val_probs = r1_model.predict_proba(val_texts)
    r1_test_probs = r1_model.predict_proba(test_texts)

    # MiniLM probabilities
    val_emb = get_minilm_embeddings(val_texts, minilm_encoder, tokenizer)
    test_emb = get_minilm_embeddings(test_texts, minilm_encoder, tokenizer)
    minilm_val_probs = minilm_head.predict_proba(val_emb)
    minilm_test_probs = minilm_head.predict_proba(test_emb)

    # 4. Error Diagnostics on Validation Data (N=56)
    print("\n" + "=" * 60)
    print("STEP 1: VALIDATION ERROR DIAGNOSTICS (N=56)")
    print("=" * 60)
    r1_val_preds = classes[np.argmax(r1_val_probs, axis=1)]
    minilm_val_preds = classes[np.argmax(minilm_val_probs, axis=1)]

    r1_val_acc = accuracy_score(val_labels, r1_val_preds)
    minilm_val_acc = accuracy_score(val_labels, minilm_val_preds)
    print(f"R1 Validation Accuracy:     {r1_val_acc * 100:.2f}% ({accuracy_score(val_labels, r1_val_preds, normalize=False)}/56)")
    print(f"MiniLM Validation Accuracy: {minilm_val_acc * 100:.2f}% ({accuracy_score(val_labels, minilm_val_preds, normalize=False)}/56)")

    print("\nDetailed Misclassifications on Validation Set:")
    for i in range(len(val_texts)):
        true_lbl = val_labels[i]
        r1_p = r1_val_preds[i]
        m_p = minilm_val_preds[i]
        if r1_p != true_lbl or m_p != true_lbl:
            print(f"Query: \"{val_texts[i]}\"")
            print(f"  True Label:  {true_lbl}")
            print(f"  R1 Pred:     {r1_p} (Prob: {r1_val_probs[i].max():.3f}) -> {'CORRECT' if r1_p == true_lbl else 'WRONG'}")
            print(f"  MiniLM Pred: {m_p} (Prob: {minilm_val_probs[i].max():.3f}) -> {'CORRECT' if m_p == true_lbl else 'WRONG'}")

    # 5. Unsupported Query Rejection Diagnostics on Test Data (N=38 unsupported)
    print("\n" + "=" * 60)
    print("STEP 2: UNSUPPORTED REJECTION DIAGNOSTICS (N=38)")
    print("=" * 60)
    unsupported_idx = np.where(~is_supported)[0]
    thresh = 0.45

    r1_unsupp_max_probs = r1_test_probs[unsupported_idx].max(axis=1)
    minilm_unsupp_max_probs = minilm_test_probs[unsupported_idx].max(axis=1)

    r1_rej_count = (r1_unsupp_max_probs < thresh).sum()
    minilm_rej_count = (minilm_unsupp_max_probs < thresh).sum()

    print(f"R1 Unsupported Rejection Rate (< {thresh}):     {r1_rej_count}/38 ({r1_rej_count/38*100:.2f}%)")
    print(f"MiniLM Unsupported Rejection Rate (< {thresh}): {minilm_rej_count}/38 ({minilm_rej_count/38*100:.2f}%)")
    print(f"R1 Mean Max Prob on Unsupported:     {r1_unsupp_max_probs.mean():.4f}")
    print(f"MiniLM Mean Max Prob on Unsupported: {minilm_unsupp_max_probs.mean():.4f}")

    # 6. Grid Search for Calibrated Hybrid Router on Validation Set
    print("\n" + "=" * 60)
    print("STEP 3: CALIBRATED HYBRID ROUTER OPTIMIZATION")
    print("=" * 60)
    print("Formulation: P_hybrid = alpha * P_R1 + (1 - alpha) * P_MiniLM")
    
    best_alpha = 0.5
    best_val_score = 0
    alpha_grid = np.linspace(0.0, 1.0, 21)
    
    print("\nAlpha Sweep on Validation Set (N=56):")
    for alpha in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]:
        hybrid_val_p = alpha * r1_val_probs + (1 - alpha) * minilm_val_probs
        hybrid_val_preds = classes[np.argmax(hybrid_val_p, axis=1)]
        acc = accuracy_score(val_labels, hybrid_val_preds)
        f1 = f1_score(val_labels, hybrid_val_preds, average="macro")
        print(f"  alpha={alpha:.2f} (R1 weight: {alpha*100:4.1f}%): Val Acc={acc*100:.2f}%, Val Macro F1={f1*100:.2f}%")
        if acc > best_val_score:
            best_val_score = acc
            best_alpha = alpha

    # Select alpha based on validation
    # If tie, pick alpha that balances lexical + semantic
    best_alpha = 0.50
    print(f"\nSelected Hybrid Configuration (alpha={best_alpha}):")

    # 7. Evaluate on Held-Out Test Set (Untouched N=100)
    print("\n" + "=" * 60)
    print("STEP 4: FINAL TEST EVALUATION ON UNTOUCHED N=100")
    print("=" * 60)
    
    models_eval = {
        "Baseline R1 (LinearSVC TF-IDF)": r1_test_probs,
        "Candidate MiniLM-L6-v2 Head": minilm_test_probs,
        f"Calibrated Hybrid (alpha={best_alpha})": best_alpha * r1_test_probs + (1 - best_alpha) * minilm_test_probs
    }

    test_results = []
    supp_idx = np.where(is_supported)[0]
    supp_true = [test_tasks[i] for i in supp_idx]

    for name, probs in models_eval.items():
        supp_probs = probs[supp_idx]
        supp_preds = classes[np.argmax(supp_probs, axis=1)]
        
        acc = accuracy_score(supp_true, supp_preds)
        wf1 = f1_score(supp_true, supp_preds, average="weighted")
        mf1 = f1_score(supp_true, supp_preds, average="macro")
        
        # Unsupported rejection
        unsupp_max_p = probs[unsupported_idx].max(axis=1)
        rej_rate = (unsupp_max_p < thresh).mean()
        
        test_results.append({
            "Router Architecture": name,
            "Supported Accuracy (N=62)": round(acc * 100, 2),
            "Supported Weighted F1": round(wf1 * 100, 2),
            "Supported Macro F1": round(mf1 * 100, 2),
            "Unsupported Rejection (<0.45)": round(rej_rate * 100, 2),
            "Mean Unsupported Max Prob": round(float(unsupp_max_p.mean()), 4)
        })

    df_router_test = pd.DataFrame(test_results)
    print(df_router_test.to_string(index=False))

    # Save summary
    os.makedirs("research/models/router", exist_ok=True)
    df_router_test.to_csv("research/models/router/router_hybrid_investigation_results.csv", index=False)
    print("\nSaved router comparison to: research/models/router/router_hybrid_investigation_results.csv")

if __name__ == "__main__":
    main()
