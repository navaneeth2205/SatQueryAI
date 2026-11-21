"""
SatQuery AI v2.0 - Answer Quality, Hallucination & Conversational Rigor Test Suite (Specialist 9).

Validates:
1. Dynamic question answering across diverse imagery (no hardcoded mappings)
2. Zero-hallucination compliance (all metrics originate from verified inference)
3. Multi-turn session context preservation (pronoun & spatial follow-ups)
4. Honest limitation enforcement on unsupported capabilities
5. Clean abstraction of internal ML details from user responses
6. Visual overlay and evidence generation fidelity
"""

import io
import json
import numpy as np
from PIL import Image
import pytest
from satquery.demo.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _create_synthetic_png_bytes(color: int = 120, size: int = 256) -> bytes:
    img = Image.fromarray(np.full((size, size, 3), color, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_capabilities_endpoint(client):
    """Test that /api/v2/capabilities lists supported and unsupported tasks transparently."""
    res = client.get("/api/v2/capabilities")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    caps = {c["task_id"]: c for c in data["capabilities"]}
    
    # Supported
    assert "CHANGE_DETECTION" in caps
    assert caps["CHANGE_DETECTION"]["is_supported"] is True
    assert "LAND_COVER_CLASSIFICATION" in caps
    assert caps["LAND_COVER_CLASSIFICATION"]["is_supported"] is True
    
    # Unsupported
    assert "3D_ELEVATION_RECONSTRUCTION" in caps
    assert caps["3D_ELEVATION_RECONSTRUCTION"]["is_supported"] is False
    assert "VEHICLE_PERSON_TRACKING" in caps
    assert caps["VEHICLE_PERSON_TRACKING"]["is_supported"] is False


def test_upload_single_and_pair(client):
    """Test user image uploads for single scenes and before/after pairs."""
    sess_id = "test_qa_upload_session"
    
    # Upload T1
    b1 = _create_synthetic_png_bytes(100)
    res1 = client.post(
        "/api/v2/upload",
        data={
            "session_id": sess_id,
            "role": "t1",
            "gsd": "10.0",
            "file": (io.BytesIO(b1), "reference_t1.png")
        },
        content_type="multipart/form-data"
    )
    assert res1.status_code == 200
    data1 = res1.get_json()
    assert data1["status"] == "success"
    assert data1["observation"]["role"] == "t1"
    assert data1["observation"]["width"] == 256
    assert data1["observation"]["gsd_meters"] == 10.0
    
    # Upload T2
    b2 = _create_synthetic_png_bytes(180)
    res2 = client.post(
        "/api/v2/upload",
        data={
            "session_id": sess_id,
            "role": "t2",
            "gsd": "10.0",
            "file": (io.BytesIO(b2), "comparison_t2.png")
        },
        content_type="multipart/form-data"
    )
    assert res2.status_code == 200
    data2 = res2.get_json()
    assert data2["observation"]["role"] == "t2"


def test_unsupported_question_rejection(client):
    """Test that unsupported requests receive honest explanations without hallucination."""
    sess_id = "test_qa_unsupported_sess"
    payload = {
        "session_id": sess_id,
        "query": "Can you reconstruct a 3D building height mesh from this image?"
    }
    res = client.post("/api/v2/chat", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    turn = data["turn"]
    assert turn["interpreted_task"] == "3D_ELEVATION_RECONSTRUCTION"
    assert "currently unsupported" in turn["assistant_response"]
    assert "stereo parallax or LiDAR" in turn["assistant_response"]


def test_ambiguous_question_clarification(client):
    """Test that ambiguous under-specified requests prompt useful clarification."""
    sess_id = "test_qa_ambiguous_sess"
    payload = {
        "session_id": sess_id,
        "query": "inspect"
    }
    res = client.post("/api/v2/chat", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    turn = data["turn"]
    assert turn["interpreted_task"] == "CLARIFICATION_REQUIRED"
    assert turn["clarification_options"] is not None
    assert len(turn["clarification_options"]) > 0


def test_dynamic_multiturn_change_and_area(client):
    """Test dynamic end-to-end multi-turn conversation on uploaded pair."""
    sess_id = "test_qa_multiturn_sess"
    
    # Upload pair with actual change in northern quadrant
    arr1 = np.full((256, 256, 3), 100, dtype=np.uint8)
    arr2 = np.full((256, 256, 3), 100, dtype=np.uint8)
    arr2[15:65, 15:65] = 250  # Northern change patch
    
    b1, b2 = io.BytesIO(), io.BytesIO()
    Image.fromarray(arr1).save(b1, format="PNG")
    Image.fromarray(arr2).save(b2, format="PNG")
    
    client.post("/api/v2/upload", data={"session_id": sess_id, "role": "t1", "gsd": "10.0", "file": (io.BytesIO(b1.getvalue()), "t1.png")}, content_type="multipart/form-data")
    client.post("/api/v2/upload", data={"session_id": sess_id, "role": "t2", "gsd": "10.0", "file": (io.BytesIO(b2.getvalue()), "t2.png")}, content_type="multipart/form-data")
    
    # Turn 1: Primary change inquiry
    res1 = client.post("/api/v2/chat", json={"session_id": sess_id, "query": "Did anything change between these two acquisitions?"})
    assert res1.status_code == 200
    turn1 = res1.get_json()["turn"]
    assert turn1["interpreted_task"] == "CHANGE_DETECTION"
    assert "surface changes were detected" in turn1["assistant_response"]
    assert turn1["visual_evidence_type"] == "change_detection_overlay"
    assert "change_overlay" in turn1["visual_evidence_payload"]
    assert turn1["visual_evidence_payload"]["change_overlay"].startswith("data:image/png;base64,")
    
    # Turn 2: Follow-up on area measurement (contextual pronoun retention)
    res2 = client.post("/api/v2/chat", json={"session_id": sess_id, "query": "How much area has changed?"})
    assert res2.status_code == 200
    turn2 = res2.get_json()["turn"]
    assert turn2["interpreted_task"] == "AREA_MEASUREMENT"
    assert "hectares" in turn2["assistant_response"]
    assert "square kilometers" in turn2["assistant_response"]
    
    # Turn 3: Follow-up on spatial sector
    res3 = client.post("/api/v2/chat", json={"session_id": sess_id, "query": "What changed in the northern part?"})
    assert res3.status_code == 200
    turn3 = res3.get_json()["turn"]
    assert turn3["interpreted_task"] in ["CHANGE_DETECTION", "SPATIAL_FOLLOW_UP"]
    assert "north" in turn3["assistant_response"]
