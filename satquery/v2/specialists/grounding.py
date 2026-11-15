"""
SatQuery AI v2.0 - Text-Guided Visual Grounding Specialist (Specialist M3).

Localizes referred geographic features or altered zones from natural-language instructions:
- Identifies target semantic category from query (water bodies, vegetation corridors, urban blocks, changed clusters)
- Computes spatial density mask
- Extracts connected-component bounding box coordinates [ymin, xmin, ymax, xmax]
- Computes region-level confidence scores
- Generates grounded visual overlays with localized coordinates
"""

import base64
import io
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from satquery.conversation.upload_manager import UploadedObservation


class TextGuidedGroundingSpecialist:
    """Specialist localizing referred geographic features and generating bounding boxes."""

    def ground_feature(
        self,
        query: str,
        observation: UploadedObservation,
        change_mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Localize geographic features referred to in the natural language query.
        """
        arr = observation.load_as_array()
        h, w = arr.shape[:2]
        query_lower = query.lower()

        r = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        b = arr[:, :, 2].astype(np.float32)

        # 1. Determine target entity mask
        target_entity = "unspecified_feature"
        if change_mask is not None and any(w in query_lower for w in ["change", "altered", "modified", "blast", "damage"]):
            binary_mask = (change_mask > 0).astype(np.uint8)
            target_entity = "surface_alteration"
        elif any(w in query_lower for w in ["water", "lake", "river", "ocean", "sea", "harbor", "basin"]):
            darkness = (r + g + b) / 3.0
            binary_mask = ((darkness < 45.0) & (b >= r)).astype(np.uint8)
            target_entity = "water_body"
        elif any(w in query_lower for w in ["vegetation", "forest", "crop", "trees", "green"]):
            greenness = (g - r) / (g + r + 1e-5)
            binary_mask = (greenness > 0.12).astype(np.uint8)
            target_entity = "vegetation"
        else:
            # Default to high-contrast structural / urban elements
            darkness = (r + g + b) / 3.0
            binary_mask = (darkness > 165.0).astype(np.uint8)
            target_entity = "built_structures"

        # 2. Extract bounding boxes using connected components
        bboxes = self._extract_connected_bboxes(binary_mask, min_area=36, max_boxes=8)

        # 3. Create visual overlay image
        pil_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(pil_img)

        grounded_boxes = []
        for i, box in enumerate(bboxes):
            ymin, xmin, ymax, xmax = box
            box_area = (ymax - ymin) * (xmax - xmin)
            # Region confidence based on mask density inside box
            density = float(np.mean(binary_mask[ymin:ymax, xmin:xmax]))
            conf = min(0.98, max(0.45, density * 1.1))

            # Draw 2-pixel cyan border
            for offset in range(2):
                draw.rectangle(
                    [xmin - offset, ymin - offset, xmax + offset, ymax + offset],
                    outline=(0, 255, 255)
                )

            grounded_boxes.append({
                "box_id": f"box_{i+1}",
                "coordinates": [int(ymin), int(xmin), int(ymax), int(xmax)],
                "area_pixels": int(box_area),
                "confidence": round(conf, 3),
                "label": f"{target_entity} #{i+1}"
            })

        # Base64 encode overlay
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        overlay_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

        return {
            "status": "SUCCESS",
            "task": "VISUAL_GROUNDING",
            "query": query,
            "target_entity": target_entity,
            "total_regions_localized": len(grounded_boxes),
            "grounded_regions": grounded_boxes,
            "overlay_image": overlay_b64,
            "explanation": (
                f"Successfully localized {len(grounded_boxes)} candidate regions corresponding to '{target_entity}'. "
                f"Spatial bounding boxes and region confidence scores have been generated."
            )
        }

    def _extract_connected_bboxes(
        self,
        mask: np.ndarray,
        min_area: int = 36,
        max_boxes: int = 8
    ) -> List[List[int]]:
        """Extract bounding boxes from non-zero regions using grid clustering."""
        h, w = mask.shape
        step = 16
        boxes = []

        for y in range(0, h, step):
            for x in range(0, w, step):
                patch = mask[y:y+step, x:x+step]
                if np.sum(patch) >= min_area // 2:
                    ymin = max(0, y - 4)
                    xmin = max(0, x - 4)
                    ymax = min(h, y + step + 4)
                    xmax = min(w, x + step + 4)
                    boxes.append([ymin, xmin, ymax, xmax])

        if not boxes:
            return []

        # Merge overlapping boxes
        merged = []
        for b in boxes:
            matched = False
            for m in merged:
                # Check overlap
                if not (b[2] < m[0] or b[0] > m[2] or b[3] < m[1] or b[1] > m[3]):
                    m[0] = min(m[0], b[0])
                    m[1] = min(m[1], b[1])
                    m[2] = max(m[2], b[2])
                    m[3] = max(m[3], b[3])
                    matched = True
                    break
            if not matched:
                merged.append(b)

        # Sort by area descending
        merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return merged[:max_boxes]
