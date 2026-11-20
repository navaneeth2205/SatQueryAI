"""
SatQuery AI — Regression and Forensic Unit Tests for Candidate 5 (BLIP Captioning Domain Adaptation).
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from satquery.conversation.upload_manager import UploadedObservation
from satquery.v2.specialists.vqa_captioning import RemoteSensingVQASpecialist, clean_rs_caption


REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "artifacts" / "specialists" / "blip_caption" / "blip_caption_lora_weights.pt"
PREDS_CSV_PATH = REPO_ROOT / "artifacts" / "specialists" / "blip_caption" / "finetuned_caption_test_predictions.csv"
SUMMARY_JSON_PATH = REPO_ROOT / "artifacts" / "specialists" / "blip_caption" / "forensic_verification_summary.json"


def test_checkpoint_exists_and_weights_valid():
    """Verify that the adapted LoRA checkpoint exists and contains valid, non-trivial parameters."""
    assert WEIGHTS_PATH.exists(), f"LoRA checkpoint missing at {WEIGHTS_PATH}"
    weights = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)

    assert len(weights) == 96, f"Expected 96 LoRA weight tensors, got {len(weights)}"
    
    total_trainable = sum(v.numel() for v in weights.values())
    assert total_trainable == 589824, f"Expected 589,824 trainable parameters, got {total_trainable}"

    nan_count = sum(1 for v in weights.values() if torch.isnan(v).any())
    inf_count = sum(1 for v in weights.values() if torch.isinf(v).any())
    assert nan_count == 0, "NaN detected in saved weights"
    assert inf_count == 0, "Inf detected in saved weights"

    # Verify that lora_B matrices moved from zero initialization
    lora_b_tensors = [v for k, v in weights.items() if "lora_B" in k]
    assert len(lora_b_tensors) == 48, f"Expected 48 lora_B matrices, got {len(lora_b_tensors)}"
    for b in lora_b_tensors:
        norm = b.norm().item()
        assert norm > 0.05, f"lora_B tensor appears un-updated (norm={norm})"


def test_clean_rs_caption_postprocessing():
    """Test regex post-processing for eliminating repetition loops, dangling words, and dataset noise."""
    # Test 1: trailing prepositions
    raw1 = "many buildings are located in a residential area with a"
    cleaned1 = clean_rs_caption(raw1)
    assert cleaned1 == "Many buildings are located in a residential area."

    # Test 2: RSICD noise tags
    raw2 = "commercial area near the river iec vectoring"
    cleaned2 = clean_rs_caption(raw2)
    assert cleaned2 == "Commercial area near the river."

    # Test 3: repeated phrases
    raw3 = "a parking lot and a parking lot with cars"
    cleaned3 = clean_rs_caption(raw3)
    assert "parking lot and a parking lot" not in cleaned3
    assert cleaned3.endswith(".")


def test_specialist_spectral_fallback(tmp_path):
    """Verify that spectral fallback mode operates deterministically and immediately."""
    from PIL import Image
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :, 1] = 200  # green vegetation
    img_path = tmp_path / "obs_spectral.png"
    Image.fromarray(arr).save(img_path)

    obs = UploadedObservation(
        observation_id="test_spectral_obs",
        session_id="test_sess",
        role="baseline",
        original_name="obs_spectral.png",
        stored_path=img_path,
        width=100,
        height=100,
        channels=3,
        modality="OPTICAL",
        gsd_meters=1.0
    )

    specialist = RemoteSensingVQASpecialist(caption_engine="spectral")
    res = specialist.generate_caption(obs)

    assert res["task"] == "SCENE_CAPTIONING"
    assert res["model_mode"] == "SPECTRAL_FALLBACK"
    assert "vegetative landscape" in res["caption"].lower()
    assert res["dimensions"] == "100x100"
    assert "vegetation_pct" in res["metrics"]


def test_specialist_adapted_lora_generation(tmp_path):
    """Verify that the specialist can execute the adapted model or fallback safely."""
    from PIL import Image
    arr = np.full((128, 128, 3), 120, dtype=np.uint8)
    img_path = tmp_path / "obs_lora.png"
    Image.fromarray(arr).save(img_path)

    obs = UploadedObservation(
        observation_id="test_lora_obs",
        session_id="test_sess_lora",
        role="baseline",
        original_name="obs_lora.png",
        stored_path=img_path,
        width=128,
        height=128,
        channels=3,
        modality="OPTICAL",
        gsd_meters=1.0
    )

    specialist = RemoteSensingVQASpecialist(caption_engine="auto", lora_weights_path=str(WEIGHTS_PATH))
    res = specialist.generate_caption(obs)

    assert res["task"] == "SCENE_CAPTIONING"
    assert res["model_mode"] in ["ADAPTED_LORA", "PRETRAINED_FALLBACK", "SPECTRAL_FALLBACK"]
    assert len(res["caption"]) > 0
    assert res["caption"].endswith(".")
    assert len(res["tokens"]) > 0


def test_held_out_predictions_and_metrics_integrity():
    """Verify that held-out test predictions and forensic summary match requirements."""
    assert PREDS_CSV_PATH.exists(), f"Predictions CSV missing at {PREDS_CSV_PATH}"
    df = pd.read_csv(PREDS_CSV_PATH)
    assert len(df) == 1093, f"Expected 1,093 evaluated test images, got {len(df)}"
    for ref_col in ["reference_1", "reference_2", "reference_3", "reference_4", "reference_5"]:
        assert ref_col in df.columns, f"Missing reference column {ref_col}"
        assert df[ref_col].notna().all(), f"NaN found in {ref_col}"

    assert SUMMARY_JSON_PATH.exists(), f"Summary JSON missing at {SUMMARY_JSON_PATH}"
    with open(SUMMARY_JSON_PATH, "r") as f:
        summary = json.load(f)

    assert summary["test_samples_count"] == 1093
    assert summary["references_per_image"] == 5

    metrics = summary["metrics_comparison"]
    assert "pretrained_baseline" in metrics
    assert "adapted_lora" in metrics

    base_b4 = metrics["pretrained_baseline"]["BLEU-4"]
    lora_b4 = metrics["adapted_lora"]["BLEU-4"]
    assert lora_b4 > base_b4, f"Adapted BLEU-4 ({lora_b4}) must exceed baseline ({base_b4})"

    base_meteor = metrics["pretrained_baseline"]["METEOR"]
    lora_meteor = metrics["adapted_lora"]["METEOR"]
    assert lora_meteor > base_meteor, f"Adapted METEOR ({lora_meteor}) must exceed baseline ({base_meteor})"

    assert len(summary["representative_examples"]) >= 20, "Must include at least 20 representative examples"
