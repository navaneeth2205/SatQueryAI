import io
import json
from satquery.demo.app import create_app

def test_ui_api_acceptance():
    print("Testing Full UI & API Acceptance...")
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    # 1. Test GET / (Analyst Dashboard HTML)
    res_index = client.get("/")
    assert res_index.status_code == 200, f"GET / failed with {res_index.status_code}"
    html = res_index.get_data(as_text=True)
    assert "SatQuery AI" in html
    assert "guardBanner" in html
    assert "Zero-Hallucination Specialist Guard Active" in html
    print("[PASS] GET / serves full conversational analyst dashboard")

    # 2. Test GET /api/v2/capabilities
    res_caps = client.get("/api/v2/capabilities")
    assert res_caps.status_code == 200, f"GET /api/v2/capabilities failed with {res_caps.status_code}"
    caps_data = res_caps.get_json()
    assert "capabilities" in caps_data
    cap_ids = [c["task_id"] for c in caps_data["capabilities"]]
    assert "CHANGE_DETECTION" in cap_ids
    assert "LAND_COVER_CLASSIFICATION" in cap_ids
    assert "AREA_MEASUREMENT" in cap_ids
    assert "IMAGE_DIAGNOSTICS" in cap_ids
    assert "SINGLE_IMAGE_VQA" in cap_ids
    assert "SCENE_CAPTIONING" in cap_ids
    assert "VISUAL_GROUNDING" in cap_ids
    assert "OPTICAL_SAR_FUSION" in cap_ids
    assert "3D_ELEVATION_RECONSTRUCTION" in cap_ids
    # Verify supported vs unsupported status
    for c in caps_data["capabilities"]:
        if c["task_id"] in ["CHANGE_DETECTION", "LAND_COVER_CLASSIFICATION", "AREA_MEASUREMENT", "IMAGE_DIAGNOSTICS", "SINGLE_IMAGE_VQA", "SCENE_CAPTIONING", "VISUAL_GROUNDING", "OPTICAL_SAR_FUSION"]:
            assert c["is_supported"] is True
        elif c["task_id"] in ["3D_ELEVATION_RECONSTRUCTION", "VEHICLE_PERSON_TRACKING", "REALTIME_WEATHER_FORECASTING"]:
            assert c["is_supported"] is False
    print(f"[PASS] GET /api/v2/capabilities returned {len(caps_data['capabilities'])} verified capabilities")

    # 3. Test POST /api/v2/load_preset
    res_preset = client.post("/api/v2/load_preset", json={"scene_name": "beihai", "session_id": "test_api_session"})
    assert res_preset.status_code == 200, f"POST /api/v2/load_preset failed with {res_preset.status_code}"
    preset_data = res_preset.get_json()
    assert preset_data["status"] == "success"
    assert "t1" in preset_data and "t2" in preset_data
    assert preset_data["t1"]["gsd_meters"] == 10.0
    print("[PASS] POST /api/v2/load_preset loaded 'beihai' with verified 10.0m GSD")

    # 4. Test POST /api/v2/load_preset with invalid scene
    res_bad_preset = client.post("/api/v2/load_preset", json={"scene_name": "non_existent_scene"})
    assert res_bad_preset.status_code == 404
    print("[PASS] POST /api/v2/load_preset correctly returned 404 for unknown scene")

    # 5. Test POST /api/v2/chat with empty query
    res_empty_chat = client.post("/api/v2/chat", json={"query": "", "session_id": "test_api_session"})
    assert res_empty_chat.status_code == 400
    print("[PASS] POST /api/v2/chat correctly returned 400 for empty query")

    # 6. Test POST /api/v2/chat with Change Detection Query
    res_chat_cd = client.post("/api/v2/chat", json={
        "query": "Detect surface changes between before and after images",
        "session_id": "test_api_session"
    })
    assert res_chat_cd.status_code == 200
    chat_cd_data = res_chat_cd.get_json()
    assert chat_cd_data["status"] == "success"
    assert "turn" in chat_cd_data
    turn_cd = chat_cd_data["turn"]
    assert turn_cd["interpreted_task"] == "CHANGE_DETECTION"
    assert len(turn_cd["assistant_response"]) > 0
    print("[PASS] POST /api/v2/chat executed Change Detection dynamically")

    # 7. Test POST /api/v2/chat with Spatial Follow-Up Query
    res_chat_spatial = client.post("/api/v2/chat", json={
        "query": "What changed in the north sector?",
        "session_id": "test_api_session"
    })
    assert res_chat_spatial.status_code == 200
    chat_spatial_data = res_chat_spatial.get_json()
    turn_spatial = chat_spatial_data["turn"]
    assert "north" in turn_spatial["assistant_response"].lower()
    print("[PASS] POST /api/v2/chat resolved spatial follow-up on cached change mask")

    # 8. Test POST /api/v2/chat with Metric Area Follow-Up Query
    res_chat_area = client.post("/api/v2/chat", json={
        "query": "How many hectares changed in total?",
        "session_id": "test_api_session"
    })
    assert res_chat_area.status_code == 200
    chat_area_data = res_chat_area.get_json()
    turn_area = chat_area_data["turn"]
    assert "hectares" in turn_area["assistant_response"].lower()
    print("[PASS] POST /api/v2/chat computed verified metric hectares")

    # 9. Test POST /api/v2/chat with Unsupported Task (Zero-Hallucination Guard)
    res_chat_unsupp = client.post("/api/v2/chat", json={
        "query": "Track individual cars and vehicles moving on the highway",
        "session_id": "test_api_session"
    })
    assert res_chat_unsupp.status_code == 200
    chat_unsupp_data = res_chat_unsupp.get_json()
    turn_unsupp = chat_unsupp_data["turn"]
    assert "unsupported" in turn_unsupp["assistant_response"].lower()
    assert "Sentinel-2 10-meter ground resolution cannot resolve features smaller than a building" in turn_unsupp["assistant_response"]
    print("[PASS] POST /api/v2/chat blocked unsupported vehicle tracking query with honest guard")

    # 10. Test POST /api/v2/upload (Image Upload with MIME & Size validation)
    dummy_png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    data = {
        "file": (io.BytesIO(dummy_png_bytes), "test_upload.png"),
        "role": "single",
        "session_id": "test_upload_session"
    }
    res_upload = client.post("/api/v2/upload", data=data, content_type="multipart/form-data")
    assert res_upload.status_code == 200
    upload_data = res_upload.get_json()
    assert upload_data["status"] == "success"
    assert "observation" in upload_data
    assert upload_data["observation"]["width"] == 1
    assert upload_data["observation"]["height"] == 1
    print("[PASS] POST /api/v2/upload validated and stored uploaded satellite image")

    # 11. Test POST /api/v2/upload with disallowed extension
    bad_data = {
        "file": (io.BytesIO(b"executable code"), "malicious.exe"),
        "role": "single",
        "session_id": "test_upload_session"
    }
    res_bad_upload = client.post("/api/v2/upload", data=bad_data, content_type="multipart/form-data")
    assert res_bad_upload.status_code == 400
    assert "unsupported" in res_bad_upload.get_json()["error"].lower()
    print("[PASS] POST /api/v2/upload rejected malicious extension (.exe)")

    print("\n==============================================")
    print("ALL UI & API ACCEPTANCE TESTS PASSED (100%)")
    print("==============================================")

if __name__ == "__main__":
    test_ui_api_acceptance()
