"""
Inspect Validation Misclassifications
"""
import pandas as pd
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

df = pd.read_csv("data/starter_queries.csv")
val = df[df["split"] == "val"].reset_index(drop=True)
val_texts = val["query"].tolist()
val_labels = val["task"].tolist()

r1 = joblib.load("artifacts/v2_candidates/router/R1_LinearSVC_PlattCalibrated_FeatureUnion.joblib")
minilm_head = joblib.load("research/models/router/R_MiniLM_Classifier_Head.joblib")
tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
enc.eval()

inputs = tok(val_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
with torch.no_grad():
    out = enc(**inputs)
    mask = inputs["attention_mask"].unsqueeze(-1)
    emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
    emb = torch.nn.functional.normalize(emb, p=2, dim=1).cpu().numpy()

classes = r1.classes_
r1_preds = r1.predict(val_texts)
m_preds = minilm_head.predict(emb)
h_p = 0.5 * r1.predict_proba(val_texts) + 0.5 * minilm_head.predict_proba(emb)
h_preds = classes[np.argmax(h_p, axis=1)]

print(f"Total Validation Queries: {len(val_texts)}")
print(f"R1 Accuracy:     {(r1_preds == val_labels).sum()}/56 ({(r1_preds == val_labels).mean()*100:.2f}%)")
print(f"MiniLM Accuracy: {(m_preds == val_labels).sum()}/56 ({(m_preds == val_labels).mean()*100:.2f}%)")
print(f"Hybrid Accuracy: {(h_preds == val_labels).sum()}/56 ({(h_preds == val_labels).mean()*100:.2f}%)")

for i in range(len(val)):
    lbl = val_labels[i]
    r = r1_preds[i]
    m = m_preds[i]
    h = h_preds[i]
    if r != lbl or m != lbl or h != lbl:
        print(f"\nVAL #{i} | TRUE: {lbl}")
        print(f"  Query: \"{val_texts[i]}\"")
        print(f"  R1: {r} ({'OK' if r==lbl else 'FAIL'}) | MiniLM: {m} ({'OK' if m==lbl else 'FAIL'}) | Hyb: {h} ({'OK' if h==lbl else 'FAIL'})")
