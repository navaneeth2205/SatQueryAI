"""
Comprehensive verification test for SatQuery AI v2.0 Conversational Intelligence.
Tests all 10 required questions from Part 11 of the Master Prompt:
1. "What is visible in this image?"
2. "Is there vegetation in this region?"
3. "What changes occurred between these images?"
4. "Explain the highlighted region."
5. "Why did the system identify this as a change?"
6. "What is NDVI?"
7. "What is SAR imagery?"
8. "Can you explain that in simpler words?"
9. "What about the northern region?"
10. "How reliable is this result?"
"""

import sys
from pathlib import Path

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from satquery.conversation.engine import ConversationalEngine


def run_conversational_tests():
    print("================================================================")
    print("Testing Conversational Intelligence: All 10 Master Prompt Queries")
    print("================================================================")
    
    engine = ConversationalEngine()
    session_id = "test_conversation_audit_v2"
    
    # Preload Beirut preset images to test with real authentic Sentinel-2 imagery
    beirut_dir = None
    for split in ("train", "val", "test"):
        candidate = REPO_ROOT / "data" / "oscd" / split / "beirut"
        if candidate.exists() and (candidate / "t1.png").exists():
            beirut_dir = candidate
            break
            
    assert beirut_dir is not None, "Beirut scene folder not found in data/oscd!"
    with open(beirut_dir / "t1.png", "rb") as f:
        t1_bytes = f.read()
    with open(beirut_dir / "t2.png", "rb") as f:
        t2_bytes = f.read()

    print("\n[Step 0] Mounting authentic Sentinel-2 observation pair (Beirut Port)...")
    engine.handle_upload(session_id, t1_bytes, "beirut_t1.png", role="t1", gsd_hint=10.0)
    engine.handle_upload(session_id, t2_bytes, "beirut_t2.png", role="t2", gsd_hint=10.0)
    print("Observation T1 and T2 successfully mounted with 10.0m GSD.")

    test_queries = [
        # 1. General image question
        ("Q1", "What is visible in this image?", ["scene", "vegetation", "water", "urban"]),
        # 2. General presence question
        ("Q2", "Is there vegetation in this region?", ["vegetation", "canopy", "%"]),
        # 3. Analytical question
        ("Q3", "What changes occurred between these images?", ["change", "%", "cluster"]),
        # 4. Contextual follow-up: Explain highlighted region
        ("Q4", "Explain the highlighted region.", ["highlighted", "cluster", "alteration"]),
        # 5. Contextual follow-up: Why change identified
        ("Q5", "Why did the system identify this as a change?", ["feature divergence", "siamese", "threshold"]),
        # 6. Educational: NDVI
        ("Q6", "What is NDVI?", ["normalized difference vegetation index", "nir", "red"]),
        # 7. Educational: SAR
        ("Q7", "What is SAR imagery?", ["synthetic aperture radar", "microwave", "cloud"]),
        # 8. Follow-up: Simpler words
        ("Q8", "Can you explain that in simpler words?", ["simple", "satellite", "pictures"]),
        # 9. Spatial follow-up: Northern region
        ("Q9", "What about the northern region?", ["north", "%"]),
        # 10. Contextual follow-up: Reliability
        ("Q10", "How reliable is this result?", ["reliable", "10", "gsd", "confidence"])
    ]

    all_passed = True

    for q_id, query, expected_keywords in test_queries:
        print(f"\n--- Testing {q_id}: \"{query}\" ---")
        turn = engine.process_message(session_id, query)
        resp = turn.assistant_response
        task = turn.interpreted_task

        print(f"Interpreted Task : {task}")
        print(f"Assistant Answer : {resp[:180]}... [length {len(resp)} chars]")

        # Assertion 1: Must never return the generic canned response
        assert "Analysis completed. Please let me know" not in resp, (
            f"FAILED {q_id}: returned forbidden generic response!"
        )
        assert len(resp) > 30, f"FAILED {q_id}: response too short ({len(resp)} chars)!"

        # Assertion 2: Expected keywords check
        matches = [kw for kw in expected_keywords if kw.lower() in resp.lower()]
        if not matches:
            print(f"[FAIL] Expected at least one of {expected_keywords} in answer!")
            all_passed = False
        else:
            print(f"[PASS] {q_id} passed! Matched cues: {matches}")

    print("\n================================================================")
    if all_passed:
        print("ALL 10 CONVERSATIONAL INTELLIGENCE TESTS PASSED 100%!")
    else:
        print("SOME TESTS FAILED EXPECTED KEYWORD CHECKS!")
    print("================================================================")
    assert all_passed


if __name__ == "__main__":
    run_conversational_tests()
