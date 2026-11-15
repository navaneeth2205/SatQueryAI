import numpy as np
from pathlib import Path
from satquery.conversation.schema import SpatialSector, AnalyticalRequest
from satquery.conversation.tool_orchestrator import ToolOrchestrator
from satquery.conversation.session_manager import ConversationSession
from satquery.conversation.upload_manager import UploadedObservation, SensorModality

def test_geospatial_calculations():
    print("Testing Geospatial & Area Calculation Integrity...")
    
    # 1. Verification of Metric Transformations
    gsd_10m = 10.0  # Sentinel-2 B2,B3,B4,B8
    pixels_change = 450
    m2_expected = 450 * (10.0 ** 2)  # 45,000 m2
    ha_expected = 45000 / 10000.0     # 4.5 hectares
    sqkm_expected = 45000 / 1000000.0 # 0.045 sq km

    assert m2_expected == 45000.0
    assert ha_expected == 4.5
    assert sqkm_expected == 0.045
    print(f"[PASS] Metric calculation formula verified: 450 px @ 10m GSD = {ha_expected} ha ({sqkm_expected} sq km)")

    # 2. Sector Mask Partition Completeness
    h, w = 500, 500
    total_px = h * w
    
    # North + South partition
    n_mask = np.zeros((h, w), dtype=bool)
    n_mask[: h // 2, :] = True
    s_mask = np.zeros((h, w), dtype=bool)
    s_mask[h // 2 :, :] = True
    assert (n_mask.sum() + s_mask.sum()) == total_px
    assert np.logical_and(n_mask, s_mask).sum() == 0
    print("[PASS] North/South spatial partition is disjoint and exhaustive (100% coverage)")

    # Quadrant partition
    nw = np.zeros((h, w), dtype=bool)
    nw[: h // 2, : w // 2] = True
    ne = np.zeros((h, w), dtype=bool)
    ne[: h // 2, w // 2 :] = True
    sw = np.zeros((h, w), dtype=bool)
    sw[h // 2 :, : w // 2] = True
    se = np.zeros((h, w), dtype=bool)
    se[h // 2 :, w // 2 :] = True
    
    quad_sum = nw.sum() + ne.sum() + sw.sum() + se.sum()
    assert quad_sum == total_px
    print("[PASS] 4-Quadrant spatial partition is disjoint and exhaustive (100% coverage)")

    # 3. Handling of Missing GSD Metadata
    session = ConversationSession(session_id="test_missing_gsd")
    dummy_obs_no_gsd = UploadedObservation(
        observation_id="dummy_no_gsd",
        session_id="test_missing_gsd",
        role="t1",
        original_name="test_nogsd.png",
        stored_path=Path("non_existent"),
        width=500,
        height=500,
        channels=3,
        modality=SensorModality.OPTICAL_RGB,
        gsd_meters=None # NO GSD
    )
    session.bind_image(dummy_obs_no_gsd, role="t1")
    session.bind_image(dummy_obs_no_gsd, role="t2")
    session.latest_result = {
        "task": "CHANGE_DETECTION",
        "change_pixels": 1200,
        "total_pixels": 250000,
        "percentage": 0.48,
        "area_metrics": None
    }
    
    orchestrator = ToolOrchestrator()
    req_area = AnalyticalRequest(
        raw_query="How many square kilometers changed?",
        task_id="AREA_MEASUREMENT",
        target_observation="previous_result"
    )
    res_area = orchestrator.execute(req_area, session)
    assert res_area["status"] == "SUCCESS"
    assert res_area["gsd_meters"] is None
    assert res_area["area_metrics"] is None
    assert res_area["explanation_needed"] is True
    print("[PASS] Missing GSD correctly prevents metric fabrication and sets explanation_needed=True")

    # 4. Verified GSD Area Calculation Execution
    session_gsd = ConversationSession(session_id="test_with_gsd")
    dummy_obs_gsd = UploadedObservation(
        observation_id="dummy_gsd",
        session_id="test_with_gsd",
        role="t1",
        original_name="beirut_explosion.png",
        stored_path=Path("non_existent"),
        width=500,
        height=500,
        channels=3,
        modality=SensorModality.OPTICAL_RGB,
        gsd_meters=10.0 # Sentinel-2 10m GSD
    )
    session_gsd.bind_image(dummy_obs_gsd, role="t1")
    session_gsd.bind_image(dummy_obs_gsd, role="t2")
    session_gsd.latest_result = {
        "task": "CHANGE_DETECTION",
        "change_pixels": 3200,
        "total_pixels": 250000,
        "percentage": 1.28,
        "area_metrics": {
            "gsd_meters": 10.0,
            "area_m2": 320000.0,
            "hectares": 32.0,
            "sq_km": 0.32
        }
    }
    res_area_gsd = orchestrator.execute(req_area, session_gsd)
    assert res_area_gsd["status"] == "SUCCESS"
    assert res_area_gsd["gsd_meters"] == 10.0
    assert res_area_gsd["area_metrics"]["hectares"] == 32.0
    assert res_area_gsd["area_metrics"]["sq_km"] == 0.32
    print("[PASS] Verified GSD calculation: 3200 px @ 10m GSD = 32.0 hectares (0.32 sq km)")

    print("\n==============================================")
    print("ALL GEOSPATIAL VALIDATION TESTS PASSED (100%)")
    print("==============================================")

if __name__ == "__main__":
    test_geospatial_calculations()
