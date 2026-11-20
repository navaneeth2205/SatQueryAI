"""
Agent 6: Change Detection Specialist Verification & Reproduction Script.
Authoritative Benchmark: OSCD (Onera Satellite Change Detection) RGB Dataset.
Model Architecture: Siamese ResNet-18 scSE U-Net (diff_cat fusion).

Reproduces:
1. Original Verified Baseline (CD2 TTA, tau=0.45, min_area=0, 3-way TTA)
2. Agent 6 Optimized Model (CD2 4-way TTA, tau=0.41, min_area=25, 4-way TTA)
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import scipy.ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data" / "oscd"
VAL_DIRS = sorted([d for d in (DATA_DIR / "val").iterdir() if d.is_dir()])
TEST_DIRS = sorted([d for d in (DATA_DIR / "test").iterdir() if d.is_dir()])

VAL_NPZ = REPO_ROOT / "artifacts" / "specialists" / "cd_val_probs.npz"
TEST_NPZ = REPO_ROOT / "artifacts" / "specialists" / "cd_test_probs.npz"

def apply_postprocessing(prob_map, threshold=0.45, min_area=0, morph_opening=False):
    binary = (prob_map >= threshold)
    if morph_opening and np.any(binary):
        binary = scipy.ndimage.binary_opening(binary, structure=np.ones((3, 3), dtype=bool))
    if min_area > 1 and np.any(binary):
        labeled, num = scipy.ndimage.label(binary)
        if num > 0:
            sizes = scipy.ndimage.sum(binary, labeled, range(1, num + 1))
            keep = np.zeros(num + 1, dtype=bool)
            keep[1:] = sizes >= min_area
            binary = keep[labeled]
    return binary

def evaluate_scene(prob, gt, threshold=0.45, min_area=0, morph_opening=False):
    pred = apply_postprocessing(prob, threshold=threshold, min_area=min_area, morph_opening=morph_opening)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1, "iou": iou, "pixel_accuracy": acc
    }

def main():
    print("=" * 88)
    print("SATQUERY AI - AGENT 6 OSCD CHANGE DETECTION REPRODUCTION PIPELINE")
    print("=" * 88)

    if not VAL_NPZ.exists() or not TEST_NPZ.exists():
        print(f"Error: Pre-cached probability maps not found at {VAL_NPZ} or {TEST_NPZ}.")
        print("Please run scratch/generate_and_cache_prob_maps.py under acquire_gpu lock.")
        sys.exit(1)

    val_data = np.load(VAL_NPZ)
    test_data = np.load(TEST_NPZ)

    val_scenes = [d.name for d in VAL_DIRS]
    test_scenes = [d.name for d in TEST_DIRS]

    val_gts = {s.name: (np.array(Image.open(s / "cm.png")) > 0).astype(bool) for s in VAL_DIRS}
    test_gts = {s.name: (np.array(Image.open(s / "cm.png")) > 0).astype(bool) for s in TEST_DIRS}

    # 1. Baseline Evaluation on 10 Test Cities (3-way TTA, tau=0.45, Amin=0)
    base_res = {}
    tot_tp_b, tot_fp_b, tot_fn_b, tot_tn_b = 0, 0, 0, 0
    f1s_b = []
    for s in test_scenes:
        prob = test_data[f"3way_{s}"]
        m = evaluate_scene(prob, test_gts[s], threshold=0.45, min_area=0, morph_opening=False)
        base_res[s] = m
        tot_tp_b += m["tp"]
        tot_fp_b += m["fp"]
        tot_fn_b += m["fn"]
        tot_tn_b += m["tn"]
        f1s_b.append(m["f1"])

    prec_b = tot_tp_b / (tot_tp_b + tot_fp_b)
    rec_b = tot_tp_b / (tot_tp_b + tot_fn_b)
    f1_b = 2 * prec_b * rec_b / (prec_b + rec_b)
    iou_b = tot_tp_b / (tot_tp_b + tot_fp_b + tot_fn_b)
    acc_b = (tot_tp_b + tot_tn_b) / (tot_tp_b + tot_fp_b + tot_fn_b + tot_tn_b)
    macro_f1_b = float(np.mean(f1s_b))

    # 2. Optimized Evaluation on 10 Test Cities (4-way TTA, tau=0.41, Amin=25)
    opt_res = {}
    tot_tp_o, tot_fp_o, tot_fn_o, tot_tn_o = 0, 0, 0, 0
    f1s_o = []
    for s in test_scenes:
        prob = test_data[f"4way_{s}"]
        m = evaluate_scene(prob, test_gts[s], threshold=0.41, min_area=25, morph_opening=False)
        opt_res[s] = m
        tot_tp_o += m["tp"]
        tot_fp_o += m["fp"]
        tot_fn_o += m["fn"]
        tot_tn_o += m["tn"]
        f1s_o.append(m["f1"])

    prec_o = tot_tp_o / (tot_tp_o + tot_fp_o)
    rec_o = tot_tp_o / (tot_tp_o + tot_fn_o)
    f1_o = 2 * prec_o * rec_o / (prec_o + rec_o)
    iou_o = tot_tp_o / (tot_tp_o + tot_fp_o + tot_fn_o)
    acc_o = (tot_tp_o + tot_tn_o) / (tot_tp_o + tot_fp_o + tot_fn_o + tot_tn_o)
    macro_f1_o = float(np.mean(f1s_o))

    print("\nPER-CITY TEST BENCHMARK BREAKDOWN (10 OSCD HELD-OUT SCENES):")
    print(f"{'City':<14} | {'Base F1':<8} | {'Opt F1':<8} | {'Delta':<8} | {'Precision':<9} | {'Recall':<8} | {'IoU':<8} | {'Pixel Acc':<9}")
    print("-" * 88)
    for s in test_scenes:
        b_m = base_res[s]
        o_m = opt_res[s]
        delta = (o_m["f1"] - b_m["f1"]) * 100
        print(f"{s:<14} | {b_m['f1']*100:>6.2f}% | {o_m['f1']*100:>6.2f}% | {delta:>+6.2f}% | {o_m['precision']*100:>7.2f}% | {o_m['recall']*100:>6.2f}% | {o_m['iou']*100:>6.2f}% | {o_m['pixel_accuracy']*100:>7.2f}%")

    print("\n" + "=" * 88)
    print("POOLED TEST PERFORMANCE COMPARISON (3,077,936 TEST PIXELS):")
    print("=" * 88)
    print(f"{'Metric':<24} | {'Baseline (3-Way TTA, tau=0.45)':<30} | {'Optimized (4-Way TTA, tau=0.41, Amin=25)':<36} | {'Delta':<8}")
    print("-" * 106)
    print(f"{'Pooled F1 Score':<24} | {f1_b*100:>28.2f}% | {f1_o*100:>34.2f}% | {(f1_o-f1_b)*100:>+6.2f}%")
    print(f"{'Pooled Precision':<24} | {prec_b*100:>28.2f}% | {prec_o*100:>34.2f}% | {(prec_o-prec_b)*100:>+6.2f}%")
    print(f"{'Pooled Recall':<24} | {rec_b*100:>28.2f}% | {rec_o*100:>34.2f}% | {(rec_o-rec_b)*100:>+6.2f}%")
    print(f"{'Pooled IoU':<24} | {iou_b*100:>28.2f}% | {iou_o*100:>34.2f}% | {(iou_o-iou_b)*100:>+6.2f}%")
    print(f"{'Macro F1 Score':<24} | {macro_f1_b*100:>28.2f}% | {macro_f1_o*100:>34.2f}% | {(macro_f1_o-macro_f1_b)*100:>+6.2f}%")
    print(f"{'Pixel Accuracy':<24} | {acc_b*100:>28.2f}% | {acc_o*100:>34.2f}% | {(acc_o-acc_b)*100:>+6.2f}%")
    print(f"{'True Positives (TP)':<24} | {tot_tp_b:>29,d} | {tot_tp_o:>35,d} | {tot_tp_o-tot_tp_b:>+7,d}")
    print(f"{'False Positives (FP)':<24} | {tot_fp_b:>29,d} | {tot_fp_o:>35,d} | {tot_fp_o-tot_fp_b:>+7,d}")
    print(f"{'False Negatives (FN)':<24} | {tot_fn_b:>29,d} | {tot_fn_o:>35,d} | {tot_fn_o-tot_fn_b:>+7,d}")
    print("=" * 106)

if __name__ == "__main__":
    main()
