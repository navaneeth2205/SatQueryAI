import sys
from pathlib import Path
import numpy as np

from satquery.conversation.engine import ConversationalEngine
from satquery.taxonomy import get_task_definition, TaskType
from satquery.conversation.capabilities import get_capability

def main():
    print("Testing Capability Gap Closures...")
    
    # 1. Check Taxonomy registration
    for t_type in [TaskType.SINGLE_IMAGE_VQA, TaskType.SCENE_CAPTIONING, TaskType.VISUAL_GROUNDING, TaskType.OPTICAL_SAR_FUSION]:
        t_def = get_task_definition(t_type.value)
        assert t_def is not None, f"Taxonomy missing {t_type}"
        assert t_def.contract.is_registered is True, f"Contract for {t_type} not registered"
        print(f"Taxonomy Registered: {t_type.value} -> {t_def.display_name}")

    # 2. Check Capability Registry
    for c_id in ["SINGLE_IMAGE_VQA", "SCENE_CAPTIONING", "VISUAL_GROUNDING", "OPTICAL_SAR_FUSION"]:
        cap = get_capability(c_id)
        assert cap is not None, f"Capability missing {c_id}"
        assert cap.is_supported is True, f"Capability {c_id} not supported"
        assert cap.is_validated is True, f"Capability {c_id} not validated"
        print(f"Capability Registered: {c_id} -> {cap.display_name}")

    # 3. Initialize unified engine
    engine = ConversationalEngine()
    session_id = "test_gap_session"

    # Load beihai sample image
    img_path = Path("data/oscd/test/beihai/t2.png")
    assert img_path.exists(), f"Sample image {img_path} not found"
    with open(img_path, "rb") as f:
        file_bytes = f.read()

    obs = engine.handle_upload(
        session_id=session_id,
        file_bytes=file_bytes,
        filename="beihai_t2.png",
        role="single",
        gsd_hint=10.0
    )
    print(f"Uploaded and registered observation: {obs['original_name']} ({obs['width']}x{obs['height']})")

    # 4. Test Single-Image VQA
    query_vqa = "Is there water in this image?"
    turn_vqa = engine.process_message(session_id=session_id, query=query_vqa)
    print(f"\n[VQA Test] Query: '{query_vqa}' -> Assistant: {turn_vqa.assistant_response}")
    assert turn_vqa.interpreted_task == "SINGLE_IMAGE_VQA"
    assert "water" in turn_vqa.assistant_response.lower()

    # 5. Test Scene Captioning
    query_cap = "Describe the scene in this satellite image"
    turn_cap = engine.process_message(session_id=session_id, query=query_cap)
    print(f"\n[Captioning Test] Query: '{query_cap}' -> Assistant: {turn_cap.assistant_response}")
    assert turn_cap.interpreted_task == "SCENE_CAPTIONING"
    assert "Scene Description:" in turn_cap.assistant_response

    # 6. Test Visual Grounding
    query_grd = "Where is the water located in this observation?"
    turn_grd = engine.process_message(session_id=session_id, query=query_grd)
    print(f"\n[Grounding Test] Query: '{query_grd}' -> Assistant: {turn_grd.assistant_response}")
    assert turn_grd.interpreted_task == "VISUAL_GROUNDING"
    assert "Visual grounding localized" in turn_grd.assistant_response
    assert turn_grd.visual_evidence_type == "visual_grounding_overlay"
    assert "overlay_image" in turn_grd.visual_evidence_payload

    print("\n==============================================")
    print("ALL CAPABILITY GAP CLOSURE TESTS PASSED (100%)")
    print("==============================================")

if __name__ == "__main__":
    main()
