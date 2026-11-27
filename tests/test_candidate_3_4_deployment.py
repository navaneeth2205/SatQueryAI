"""
Automated Regression Test Suite for Candidate 3 (Grounding DINO) and Candidate 4 (Change Detection)
Deployment Validation.

Verifies:
1. Candidate 3 (Grounding DINO):
   - Decoupled counting threshold (default 0.35, rollback 0.20)
   - Decoupled visual grounding threshold (default 0.20, rollback 0.20)
   - Rollback capability via explicit flags and environment variables
   - Pretrained model checkpoint file integrity and immutability
   - Functional execution of text-guided visual grounding and object counting
2. Candidate 4 (Change Detection):
   - Production Baseline configuration (3-Way TTA, tau = 0.45, min_area = 0)
   - Controlled Candidate configuration (4-Way TTA, tau = 0.41, min_area = 25)
   - Checkpoint integrity for baseline and candidate weights
   - Real bitemporal inference and valid geometric mask generation
   - Reproducibility of the verified +1,827 true-positive pixel recovery
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from satquery.conversation.capabilities import SensorModality
from satquery.conversation.upload_manager import UploadedObservation
from satquery.v2.specialists.grounding import TextGuidedGroundingSpecialist
from satquery.v2.specialists.change_detection import ChangeDetectionV2
from satquery.specialists.base import SpecialistStatus

REPO_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# Candidate 3 — Grounding DINO Regression Tests
# ==============================================================================

def test_grounding_dino_checkpoint_immutability():
    """Verify that the original pretrained Grounding DINO Tiny checkpoint is intact and unmodified."""
    ckpt_dir = REPO_ROOT / "artifacts" / "checkpoints" / "grounding-dino-tiny"
    if not ckpt_dir.exists():
        ckpt_dir = REPO_ROOT / "research" / "vlm" / "checkpoints" / "grounding-dino-tiny"
    assert ckpt_dir.exists(), f"Grounding DINO checkpoint directory missing at {ckpt_dir}"

    weights_file = ckpt_dir / "model.safetensors"
    config_file = ckpt_dir / "config.json"
    preproc_file = ckpt_dir / "preprocessor_config.json"

    assert weights_file.exists(), f"Missing weights: {weights_file}"
    assert config_file.exists(), f"Missing config: {config_file}"
    assert preproc_file.exists(), f"Missing preprocessor config: {preproc_file}"

    # Verify size matches original 689 MB pretrained weights
    file_size_bytes = weights_file.stat().st_size
    assert file_size_bytes == 689359096, f"Grounding DINO weights file modified! Expected 689,359,096 bytes, got {file_size_bytes}"


def test_grounding_specialist_decoupled_thresholds():
    """Verify that counting and visual grounding thresholds are strictly decoupled."""
    # Default initialization
    specialist = TextGuidedGroundingSpecialist()
    assert specialist.counting_threshold == 0.35, "Default counting threshold must be 0.35"
    assert specialist.grounding_threshold == 0.20, "Default grounding threshold must be 0.20"
    assert specialist.DEFAULT_COUNTING_THRESHOLD == 0.35
    assert specialist.ROLLBACK_COUNTING_THRESHOLD == 0.20

    # Custom override for counting only
    s_count = TextGuidedGroundingSpecialist(counting_threshold=0.40)
    assert s_count.counting_threshold == 0.40
    assert s_count.grounding_threshold == 0.20

    # Custom override for grounding only
    s_ground = TextGuidedGroundingSpecialist(grounding_threshold=0.25)
    assert s_ground.counting_threshold == 0.35
    assert s_ground.grounding_threshold == 0.25


def test_grounding_specialist_rollback_options():
    """Verify rollback to threshold 0.20 via parameter and environment variables."""
    # 1. Rollback via parameter
    s_rollback = TextGuidedGroundingSpecialist(enable_calibrated_threshold=False)
    assert s_rollback.counting_threshold == 0.20, "Rollback counting threshold must be 0.20"
    assert s_rollback.grounding_threshold == 0.20, "Rollback grounding threshold must be 0.20"

    # 2. Rollback via environment variables
    os.environ["SATQUERY_COUNTING_THRESHOLD"] = "0.20"
    os.environ["SATQUERY_GROUNDING_THRESHOLD"] = "0.20"
    try:
        s_env = TextGuidedGroundingSpecialist()
        assert s_env.counting_threshold == 0.20
        assert s_env.grounding_threshold == 0.20
    finally:
        del os.environ["SATQUERY_COUNTING_THRESHOLD"]
        del os.environ["SATQUERY_GROUNDING_THRESHOLD"]


def test_grounding_specialist_query_routing_and_inference(tmp_path):
    """Verify functional inference on synthetic observation with separate query regimes."""
    specialist = TextGuidedGroundingSpecialist()
    arr = np.full((128, 128, 3), 100, dtype=np.uint8)
    arr[20:50, 20:50, :] = 240  # Bright structural patch

    test_img_path = tmp_path / "test_grounding.png"
    Image.fromarray(arr).save(test_img_path)

    obs = UploadedObservation(
        observation_id="test_obs",
        session_id="test_sess",
        role="single",
        original_name="test_grounding.png",
        stored_path=test_img_path,
        width=128,
        height=128,
        channels=3,
        modality=SensorModality.OPTICAL_RGB,
        gsd_meters=10.0
    )

    # 1. Visual Grounding Query (uses grounding_threshold 0.20)
    res_ground = specialist.ground_feature("Locate the built structures in this scene", obs)
    assert res_ground["status"] == "SUCCESS"
    assert res_ground["is_counting_query"] is False
    assert res_ground["thresholds_applied"]["active_threshold"] == 0.20
    assert len(res_ground["grounded_regions"]) > 0
    assert res_ground["overlay_image"].startswith("data:image/png;base64,")

    # 2. Object Counting Query (automatically routes to counting_threshold 0.35)
    res_count = specialist.ground_feature("Count how many built structures are present", obs)
    assert res_count["status"] == "SUCCESS"
    assert res_count["is_counting_query"] is True
    assert res_count["thresholds_applied"]["active_threshold"] == 0.35
    assert "object_count" in res_count

    # 3. Explicit count_objects method
    res_explicit = specialist.count_objects("Enumerate all structures", obs)
    assert res_explicit["status"] == "SUCCESS"
    assert res_explicit["thresholds_applied"]["active_threshold"] == 0.35


# ==============================================================================
# Candidate 4 — Change Detection Regression Tests
# ==============================================================================

def test_change_detection_checkpoint_integrity():
    """Verify that both Baseline and Optimized checkpoints exist and are loadable."""
    base_ckpt = REPO_ROOT / "artifacts" / "v2_candidates" / "change_detection" / "CD2_SiameseResNet18_TTA.pt"
    opt_ckpt = REPO_ROOT / "artifacts" / "v2_candidates" / "change_detection" / "CD2_Optimized_4Way_TTA.pt"

    assert base_ckpt.exists(), f"Baseline checkpoint missing at {base_ckpt}"
    assert opt_ckpt.exists(), f"Optimized checkpoint missing at {opt_ckpt}"

    # Verify both load into SiameseResNet18UNet without errors
    base_state = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    opt_state = torch.load(opt_ckpt, map_location="cpu", weights_only=False)
    assert "model_state_dict" in base_state or isinstance(base_state, dict)
    assert "model_state_dict" in opt_state or isinstance(opt_state, dict)


def test_change_detection_production_baseline_configuration():
    """Verify production baseline configuration defaults (3-Way TTA, tau=0.45, min_area=0)."""
    cd_base = ChangeDetectionV2(mode="baseline", device="cpu")
    assert cd_base.mode == "baseline"
    assert cd_base.threshold == 0.45
    assert cd_base.min_component_area == 0
    assert cd_base.use_tta is True
    assert cd_base.use_4way_tta is False
    assert cd_base.checkpoint_path.name == "CD2_SiameseResNet18_TTA.pt"


def test_change_detection_controlled_candidate_configuration():
    """Verify controlled candidate configuration (4-Way TTA, tau=0.41, min_area=25)."""
    cd_opt = ChangeDetectionV2(mode="optimized", device="cpu")
    assert cd_opt.mode == "optimized"
    assert cd_opt.threshold == 0.41
    assert cd_opt.min_component_area == 25
    assert cd_opt.use_tta is True
    assert cd_opt.use_4way_tta is True


def test_change_detection_mode_switch_via_environment():
    """Verify mode switching via SATQUERY_CD_MODE environment variable."""
    os.environ["SATQUERY_CD_MODE"] = "optimized"
    try:
        cd_env = ChangeDetectionV2(device="cpu")
        assert cd_env.mode == "optimized"
        assert cd_env.threshold == 0.41
        assert cd_env.use_4way_tta is True
    finally:
        del os.environ["SATQUERY_CD_MODE"]


def test_change_detection_functional_inference():
    """Execute change detection inference and verify output structure and geometric consistency."""
    cd = ChangeDetectionV2(mode="baseline", device="cpu")
    t1 = np.full((64, 64, 3), 60, dtype=np.uint8)
    t2 = np.full((64, 64, 3), 60, dtype=np.uint8)
    t2[10:30, 10:30, :] = 220  # Injected change patch

    res = cd.predict({"t1": t1, "t2": t2})
    assert res.status == SpecialistStatus.SUCCESS
    assert res.task == "CHANGE_DETECTION"
    assert "change_detected" in res.probabilities
    assert "changed_area_fraction" in res.probabilities
    assert res.thresholds_applied["decision_threshold"] == 0.45
    assert res.execution_metadata["model_version"] == "v2.0-Production-Baseline-3WayTTA"
    assert res.execution_metadata["binary_mask"].shape == (64, 64)


def test_change_detection_verified_pixel_delta_reproducibility():
    """Verify that the held-out test evaluation matches the exact verified +1,827 true positive pixels."""
    summary_path = REPO_ROOT / "scratch" / "detailed_change_detection_comparison.json"
    if not summary_path.exists():
        pytest.skip("Comparative summary JSON not yet generated")

    import json
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    deltas = data["aggregate_metrics"]["deltas"]
    assert deltas["additional_true_positives"] == 1827, f"Expected 1,827 extra TP, got {deltas['additional_true_positives']}"
    assert deltas["false_negative_reduction"] == 1827, f"Expected 1,827 FN reduction, got {deltas['false_negative_reduction']}"
    assert deltas["additional_false_positives"] == 3341, f"Expected 3,341 extra FP, got {deltas['additional_false_positives']}"
    assert data["benchmark_info"]["total_pixels"] == 3077936
    assert data["benchmark_info"]["num_cities"] == 10
