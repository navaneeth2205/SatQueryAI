from __future__ import annotations
"""
SatQuery AI v2.0 - Text-Guided Visual Grounding & Object Counting Specialist.

Integrates:
1. Local Grounding DINO Tiny (IDEA-Research/grounding-dino-tiny) for open-vocabulary
   semantic object localization and discrete object counting.
2. Calibrated test-time priors:
   - Scale prior suppression (R <= 0.55) to prune oversized/hallucinated boxes.
   - Spatial & directional re-ranking (weight: 0.80) to guide candidate proposals.
   - Non-Maximum Suppression (IoU threshold: 0.50) for discrete object counting.
3. Multi-spectral reflectance clustering for continuous features (water, vegetation, farmlands).
4. Full backward-compatible heuristic fallback with environment variable feature flags:
   - SATQUERY_ENABLE_NEURAL_GROUNDING (default: "1", set "0" for instant rollback)
   - SATQUERY_ENABLE_NEURAL_COUNTING  (default: "1", set "0" for instant rollback)
   - SATQUERY_COUNTING_THRESHOLD      (default: 0.35)
   - SATQUERY_GROUNDING_THRESHOLD     (default: 0.20)
"""

import base64
import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from satquery.conversation.upload_manager import UploadedObservation


class TextGuidedGroundingSpecialist:
    """
    Unified Specialist localizing referred geographic features and enumerating objects.
    Combines Grounding DINO Tiny with calibrated spatial/scale priors, continuous spectral
    analysis for amorphous biomes, and a fail-safe heuristic fallback.
    """

    # --- Threshold Registry (Preserved for Backward Compatibility) ---
    DEFAULT_COUNTING_THRESHOLD: float = 0.35
    ROLLBACK_COUNTING_THRESHOLD: float = 0.20
    DEFAULT_GROUNDING_THRESHOLD: float = 0.20
    ROLLBACK_GROUNDING_THRESHOLD: float = 0.20
    DEFAULT_THRESHOLD: float = 0.20
    CALIBRATED_THRESHOLD: float = 0.35

    # Calibrated Grounding DINO Hyperparameters
    GDINO_BOX_THRESHOLD: float = 0.15
    GDINO_TEXT_THRESHOLD: float = 0.20
    GDINO_COUNT_BOX_THRESHOLD: float = 0.25
    GDINO_NMS_THRESHOLD: float = 0.50
    GDINO_MAX_AREA_RATIO: float = 0.55
    GDINO_SPATIAL_WEIGHT: float = 0.80

    def __init__(
        self,
        counting_threshold: Optional[float] = None,
        grounding_threshold: Optional[float] = None,
        detection_threshold: Optional[float] = None,
        nms_threshold: float = 0.50,
        enable_calibrated_threshold: bool = True,
        engine: str = "auto",
        model_dir: Optional[str] = None
    ):
        self.enable_calibrated_threshold = enable_calibrated_threshold
        self.engine_preference = engine  # "auto", "grounding_dino", "heuristic"

        # 1. Resolve counting threshold
        env_count = os.environ.get("SATQUERY_COUNTING_THRESHOLD")
        if counting_threshold is not None:
            self.counting_threshold = float(counting_threshold)
        elif env_count is not None:
            self.counting_threshold = float(env_count)
        elif enable_calibrated_threshold:
            self.counting_threshold = self.DEFAULT_COUNTING_THRESHOLD
        else:
            self.counting_threshold = self.ROLLBACK_COUNTING_THRESHOLD

        # 2. Resolve visual grounding threshold
        env_ground = os.environ.get("SATQUERY_GROUNDING_THRESHOLD")
        if grounding_threshold is not None:
            self.grounding_threshold = float(grounding_threshold)
        elif detection_threshold is not None:
            self.grounding_threshold = float(detection_threshold)
        elif env_ground is not None:
            self.grounding_threshold = float(env_ground)
        elif enable_calibrated_threshold:
            self.grounding_threshold = self.DEFAULT_GROUNDING_THRESHOLD
        else:
            self.grounding_threshold = self.ROLLBACK_GROUNDING_THRESHOLD

        self.threshold = self.grounding_threshold
        self.nms_threshold = float(nms_threshold)

        # Grounding DINO Lazy Attributes
        repo_root = Path(__file__).resolve().parents[3]
        default_ckpt = repo_root / "artifacts" / "checkpoints" / "grounding-dino-tiny"
        if not default_ckpt.exists():
            default_ckpt = repo_root / "research" / "vlm" / "checkpoints" / "grounding-dino-tiny"
        self.model_dir = str(model_dir) if model_dir else (str(default_ckpt) if default_ckpt.exists() else None)

        self._dino_model = None
        self._dino_processor = None
        self._dino_device = None
        self._dino_load_failed = False

    def is_neural_grounding_enabled(self) -> bool:
        """Check feature flag for neural grounding."""
        return os.environ.get("SATQUERY_ENABLE_NEURAL_GROUNDING", "1") != "0"

    def is_neural_counting_enabled(self) -> bool:
        """Check feature flag for neural counting."""
        return os.environ.get("SATQUERY_ENABLE_NEURAL_COUNTING", "1") != "0"

    def _init_grounding_dino(self) -> bool:
        """Lazily initialize Grounding DINO model and processor."""
        if self.engine_preference == "heuristic":
            return False
        if not self.is_neural_grounding_enabled() and not self.is_neural_counting_enabled():
            return False
        if self._dino_model is not None:
            return True
        if self._dino_load_failed:
            return False

        if not self.model_dir or not os.path.exists(self.model_dir):
            self._dino_load_failed = True
            return False

        try:
            import torch
            from transformers import GroundingDinoProcessor, GroundingDinoForObjectDetection

            cert_path = repo_root / "configs" / "windows_ca_bundle.pem"
            if not cert_path.exists():
                cert_path = Path(r"C:\Users\B NAVANEETH\SatQueryAI\research\vlm\windows_ca_bundle.pem")
            if cert_path.exists():
                os.environ["SSL_CERT_FILE"] = str(cert_path)
                os.environ["REQUESTS_CA_BUNDLE"] = str(cert_path)

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._dino_processor = GroundingDinoProcessor.from_pretrained(self.model_dir)
            self._dino_model = GroundingDinoForObjectDetection.from_pretrained(self.model_dir).to(device)
            self._dino_model.eval()
            self._dino_device = device
            return True
        except Exception as e:
            print(f"Warning: Failed to load Grounding DINO ({e}). Falling back to heuristic engine.")
            self._dino_load_failed = True
            return False

    @staticmethod
    def is_counting_query(query: str) -> bool:
        """Determine whether the natural language query asks for object enumeration/counting."""
        pattern = r"\b(count|how many|number of|total number|enumerate|quantity of)\b"
        return bool(re.search(pattern, query, re.IGNORECASE))

    @classmethod
    def is_continuous_feature(cls, query: str, target_cat: Optional[str] = None) -> bool:
        """Identify continuous/amorphous features best evaluated by spectral analysis."""
        if target_cat is None:
            target_cat, _ = cls.extract_target_category(query)
        discrete_set = {
            "airplane", "airport", "baseballfield", "basketballcourt", "bridge",
            "chimney", "dam", "expressway-service-area", "expressway-toll-station",
            "golffield", "groundtrackfield", "harbor", "overpass", "ship",
            "stadium", "storage-tank", "tenniscourt", "trainstation", "vehicle",
            "windmill", "building"
        }
        if target_cat in discrete_set:
            return False
        pattern = r"\b(water|lake|river|ocean|sea|harbor basin|vegetation|forest|canopy|crop|farmland|meadow|grass|green)\b"
        return bool(re.search(pattern, query, re.IGNORECASE))

    @staticmethod
    def extract_target_category(query: str) -> Tuple[str, str]:
        """
        Extract clean category name and prompt for Grounding DINO.
        Maps natural language expressions to salient remote sensing entities.
        """
        q_lower = query.lower()

        specific_mappings = [
            ("expressway-service-area", ["expressway service area", "service area"]),
            ("expressway-toll-station", ["expressway toll station", "toll station"]),
            ("groundtrackfield", ["ground track field", "running track", "track field"]),
            ("golffield", ["golf field", "golf course"]),
            ("basketballcourt", ["basketball court"]),
            ("tenniscourt", ["tennis court"]),
            ("trainstation", ["train station", "railway station"]),
            ("storage-tank", ["storage tank", "fuel tank", "oil tank"]),
            ("baseballfield", ["baseball field", "baseball diamond"]),
            ("airplane", ["airplane", "aeroplane", "aircraft", "plane"]),
            ("airport", ["airport", "airfield", "runway"]),
            ("building", ["building", "buildings", "house", "houses", "structure", "structures"]),
            ("chimney", ["chimney", "smokestack"]),
            ("dam", ["dam"]),
            ("harbor", ["harbor", "port", "dock"]),
            ("overpass", ["overpass", "flyover"]),
            ("stadium", ["stadium", "arena"]),
            ("vehicle", ["vehicle", "car", "truck"]),
            ("bridge", ["bridge"]),
            ("windmill", ["windmill", "wind turbine"]),
            ("ship", ["ship", "vessel", "boat"])
        ]

        for cat_name, aliases in specific_mappings:
            for alias in aliases:
                if alias in q_lower:
                    return cat_name, f"a {alias}."

        words = re.findall(r"\b[a-zA-Z]{3,}\b", q_lower)
        stop_words = {"show", "where", "located", "find", "this", "that", "there", "image", "satellite", "the", "and"}
        cand = [w for w in words if w not in stop_words]
        cat = cand[-1] if cand else "object"
        return cat, f"a {cat}."

    def _calc_scale_multiplier(self, box: List[float], category: str, img_w: int, img_h: int) -> float:
        """Apply scale prior multiplier based on expected physical size."""
        x1, y1, x2, y2 = box
        box_area = max(0.0, (x2 - x1) * (y2 - y1))
        img_area = float(img_w * img_h)
        ratio = box_area / max(1.0, img_area)

        if ratio > self.GDINO_MAX_AREA_RATIO:
            return 0.05  # Strongly penalize scene-engulfing boxes

        compact_classes = {"vehicle", "airplane", "ship", "storage-tank", "windmill", "chimney"}
        if category in compact_classes and ratio > 0.15:
            return max(0.1, 1.0 - (ratio - 0.15) * 3.0)

        return 1.0

    def _calc_spatial_multiplier(self, box: List[float], query: str, img_w: int, img_h: int) -> float:
        """Apply directional re-ranking multiplier based on query spatial prepositions."""
        q_lower = query.lower()
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h

        w = self.GDINO_SPATIAL_WEIGHT

        if any(k in q_lower for k in ["on the left", "to the left", "western"]):
            return 1.0 if cx < 0.50 else (1.0 - w * (cx - 0.50))
        elif any(k in q_lower for k in ["on the right", "to the right", "eastern"]):
            return 1.0 if cx > 0.50 else (1.0 - w * (0.50 - cx))
        elif any(k in q_lower for k in ["at the top", "on the top", "upper", "northern"]):
            return 1.0 if cy < 0.50 else (1.0 - w * (cy - 0.50))
        elif any(k in q_lower for k in ["at the bottom", "on the bottom", "lower", "southern"]):
            return 1.0 if cy > 0.50 else (1.0 - w * (0.50 - cy))
        elif any(k in q_lower for k in ["in the middle", "in the center", "central"]):
            dist = np.sqrt((cx - 0.50) ** 2 + (cy - 0.50) ** 2)
            return max(0.2, 1.0 - w * dist * 1.5)

        return 1.0

    def _apply_nms(self, boxes: List[List[float]], scores: List[float], iou_thresh: float = 0.50) -> Tuple[List[List[float]], List[float]]:
        """Non-Maximum Suppression (NMS) for candidate deduplication."""
        if not boxes:
            return [], []

        b_arr = np.array(boxes, dtype=np.float32)
        s_arr = np.array(scores, dtype=np.float32)

        x1 = b_arr[:, 0]
        y1 = b_arr[:, 1]
        x2 = b_arr[:, 2]
        y2 = b_arr[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = s_arr.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(ovr <= iou_thresh)[0]
            order = order[inds + 1]

        return [boxes[k] for k in keep], [float(scores[k]) for k in keep]

    def ground_feature(
        self,
        query: str,
        observation: UploadedObservation,
        change_mask: Optional[np.ndarray] = None,
        threshold_override: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Localize geographic features referred to in the natural language query.
        Uses Grounding DINO for discrete objects and spectral heuristics for continuous features.
        """
        # Feature flag check: If neural grounding disabled, force heuristic
        if not self.is_neural_grounding_enabled() or self.engine_preference == "heuristic":
            return self._heuristic_ground_feature(query, observation, change_mask, threshold_override)

        cat_name, text_prompt = self.extract_target_category(query)
        is_counting = self.is_counting_query(query)

        # If query asks for continuous land-cover features or change mask, route to spectral heuristic
        if self.is_continuous_feature(query, cat_name) or (change_mask is not None and "change" in query.lower()):
            return self._heuristic_ground_feature(query, observation, change_mask, threshold_override)

        # Attempt Grounding DINO initialization
        if not self._init_grounding_dino():
            return self._heuristic_ground_feature(query, observation, change_mask, threshold_override)

        try:
            import torch
            arr = observation.load_as_array()
            h, w = arr.shape[:2]
            pil_img = Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")

            inputs = self._dino_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(self._dino_device)

            with torch.no_grad():
                dtype = torch.float16 if "cuda" in self._dino_device else torch.float32
                with torch.amp.autocast(device_type=self._dino_device.split(":")[0], dtype=dtype):
                    outputs = self._dino_model(**inputs)

            box_thresh = threshold_override if threshold_override is not None else (
                self.GDINO_COUNT_BOX_THRESHOLD if is_counting else self.GDINO_BOX_THRESHOLD
            )

            results = self._dino_processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs.input_ids,
                threshold=box_thresh,
                text_threshold=self.GDINO_TEXT_THRESHOLD,
                target_sizes=[(h, w)]
            )[0]

            raw_boxes = results["boxes"].cpu().numpy().tolist()
            raw_scores = results["scores"].cpu().numpy().tolist()

            if not raw_boxes:
                # Relaxed threshold retry before heuristic fallback
                results_rel = self._dino_processor.post_process_grounded_object_detection(
                    outputs,
                    input_ids=inputs.input_ids,
                    threshold=0.10,
                    text_threshold=0.15,
                    target_sizes=[(h, w)]
                )[0]
                raw_boxes = results_rel["boxes"].cpu().numpy().tolist()
                raw_scores = results_rel["scores"].cpu().numpy().tolist()

            if not raw_boxes:
                return self._heuristic_ground_feature(query, observation, change_mask, threshold_override)

            # Apply test-time scale and spatial re-ranking
            reranked_scores = []
            for b, s in zip(raw_boxes, raw_scores):
                scale_m = self._calc_scale_multiplier(b, cat_name, w, h)
                spatial_m = self._calc_spatial_multiplier(b, query, w, h)
                reranked_scores.append(s * scale_m * spatial_m)

            nms_boxes, nms_scores = self._apply_nms(raw_boxes, reranked_scores, iou_thresh=self.GDINO_NMS_THRESHOLD)

            draw_img = pil_img.copy()
            draw = ImageDraw.Draw(draw_img)
            grounded_regions = []

            for i, (b, s) in enumerate(zip(nms_boxes[:6], nms_scores[:6])):
                xmin, ymin, xmax, ymax = b
                coords_schema = [int(ymin), int(xmin), int(ymax), int(xmax)]
                area_px = int((ymax - ymin) * (xmax - xmin))

                outline_color = (0, 255, 255) if i == 0 else (255, 215, 0)
                for off in range(2):
                    draw.rectangle([xmin - off, ymin - off, xmax + off, ymax + off], outline=outline_color)

                grounded_regions.append({
                    "box_id": f"box_{i+1}",
                    "coordinates": coords_schema,
                    "bbox_xyxy": [int(xmin), int(ymin), int(xmax), int(ymax)],
                    "area_pixels": area_px,
                    "confidence": round(float(min(0.99, s)), 3),
                    "label": f"{cat_name} #{i+1}"
                })

            buf = io.BytesIO()
            draw_img.save(buf, format="PNG")
            overlay_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

            active_thresh = threshold_override if threshold_override is not None else (
                self.counting_threshold if is_counting else self.grounding_threshold
            )
            applied_regime = "counting" if is_counting else "visual_grounding"

            return {
                "status": "SUCCESS",
                "task": "VISUAL_GROUNDING",
                "query": query,
                "target_entity": cat_name,
                "is_counting_query": is_counting,
                "total_regions_localized": len(grounded_regions),
                "object_count": len(grounded_regions),
                "grounded_regions": grounded_regions,
                "overlay_image": overlay_b64,
                "model_family": "GroundingDINO_Tiny",
                "provenance": "GROUNDING_DINO_TINY",
                "thresholds_applied": {
                    "active_threshold": active_thresh,
                    "applied_regime": applied_regime,
                    "counting_threshold": self.counting_threshold,
                    "grounding_threshold": self.grounding_threshold
                },
                "explanation": (
                    f"Successfully localized {len(grounded_regions)} instances of '{cat_name}' using open-vocabulary Grounding DINO. "
                    f"Top localized region confidence: {grounded_regions[0]['confidence'] if grounded_regions else 0.0}."
                )
            }
        except Exception as e:
            print(f"Warning: Grounding DINO forward pass failed ({e}). Falling back to heuristic.")
            return self._heuristic_ground_feature(query, observation, change_mask, threshold_override)

    def count_objects(
        self,
        query: str,
        observation: UploadedObservation,
        change_mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Enumerate objects in the satellite observation.
        Uses Grounding DINO + NMS for discrete entities and connected spectral components for continuous features.
        """
        # Feature flag check: If neural counting disabled, use spectral / heuristic engine
        if not self.is_neural_counting_enabled() or self.engine_preference == "heuristic":
            return self._heuristic_ground_feature(query, observation, change_mask, self.counting_threshold)

        is_cont = self.is_continuous_feature(query)

        # Continuous features (water, vegetation, farmlands) use multi-spectral component analysis
        if is_cont or not self._init_grounding_dino():
            arr = observation.load_as_array()
            h, w = arr.shape[:2]
            q_lower = query.lower()
            r = arr[:, :, 0].astype(np.float32)
            g = arr[:, :, 1].astype(np.float32)
            b = arr[:, :, 2].astype(np.float32)

            if any(k in q_lower for k in ["water", "lake", "river"]):
                darkness = (r + g + b) / 3.0
                mask = ((darkness < 45.0) & (b >= r)).astype(np.uint8)
                target_entity = "water_body"
            elif any(k in q_lower for k in ["farmland", "crop", "meadow"]):
                greenness = (g - r) / (g + r + 1e-5)
                mask = (greenness > 0.08).astype(np.uint8)
                target_entity = "farmland"
            else:
                greenness = (g - r) / (g + r + 1e-5)
                mask = (greenness > 0.12).astype(np.uint8)
                target_entity = "vegetation_region"

            boxes = self._extract_connected_bboxes(mask, min_area=36, max_boxes=12)
            count = len(boxes)

            grounded_boxes = []
            for i, box in enumerate(boxes):
                grounded_boxes.append({
                    "box_id": f"region_{i+1}",
                    "coordinates": box,
                    "confidence": 0.85,
                    "label": f"{target_entity} #{i+1}"
                })

            return {
                "status": "SUCCESS",
                "task": "OBJECT_COUNTING",
                "query": query,
                "target_entity": target_entity,
                "object_count": count,
                "total_regions_localized": count,
                "grounded_regions": grounded_boxes,
                "model_family": "SpectralComponentAnalysis",
                "provenance": "SPECTRAL_COMPONENT_ANALYSIS",
                "thresholds_applied": {
                    "active_threshold": self.counting_threshold,
                    "applied_regime": "counting",
                    "counting_threshold": self.counting_threshold,
                    "grounding_threshold": self.grounding_threshold
                },
                "explanation": f"Detected {count} connected {target_entity} regions using multi-spectral reflectance clustering."
            }

        # Discrete objects use Grounding DINO + NMS counting
        try:
            import torch
            arr = observation.load_as_array()
            h, w = arr.shape[:2]
            pil_img = Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")

            cat_name, text_prompt = self.extract_target_category(query)

            inputs = self._dino_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(self._dino_device)

            with torch.no_grad():
                dtype = torch.float16 if "cuda" in self._dino_device else torch.float32
                with torch.amp.autocast(device_type=self._dino_device.split(":")[0], dtype=dtype):
                    outputs = self._dino_model(**inputs)

            results = self._dino_processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs.input_ids,
                threshold=self.GDINO_COUNT_BOX_THRESHOLD,
                text_threshold=self.GDINO_TEXT_THRESHOLD,
                target_sizes=[(h, w)]
            )[0]

            raw_boxes = results["boxes"].cpu().numpy().tolist()
            raw_scores = results["scores"].cpu().numpy().tolist()

            filtered_boxes = []
            filtered_scores = []
            for b, s in zip(raw_boxes, raw_scores):
                scale_m = self._calc_scale_multiplier(b, cat_name, w, h)
                if scale_m > 0.10:
                    filtered_boxes.append(b)
                    filtered_scores.append(s * scale_m)

            nms_boxes, nms_scores = self._apply_nms(filtered_boxes, filtered_scores, iou_thresh=self.GDINO_NMS_THRESHOLD)
            count = len(nms_boxes)

            grounded_regions = []
            draw_img = pil_img.copy()
            draw = ImageDraw.Draw(draw_img)

            for i, (b, s) in enumerate(zip(nms_boxes, nms_scores)):
                xmin, ymin, xmax, ymax = b
                coords_schema = [int(ymin), int(xmin), int(ymax), int(xmax)]
                for off in range(2):
                    draw.rectangle([xmin - off, ymin - off, xmax + off, ymax + off], outline=(0, 255, 255))
                grounded_regions.append({
                    "box_id": f"box_{i+1}",
                    "coordinates": coords_schema,
                    "confidence": round(float(s), 3),
                    "label": f"{cat_name} #{i+1}"
                })

            buf = io.BytesIO()
            draw_img.save(buf, format="PNG")
            overlay_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

            return {
                "status": "SUCCESS",
                "task": "OBJECT_COUNTING",
                "query": query,
                "target_entity": cat_name,
                "object_count": count,
                "total_regions_localized": count,
                "grounded_regions": grounded_regions,
                "overlay_image": overlay_b64,
                "model_family": "GroundingDINO_Tiny",
                "provenance": "GROUNDING_DINO_TINY",
                "thresholds_applied": {
                    "active_threshold": self.counting_threshold,
                    "applied_regime": "counting",
                    "counting_threshold": self.counting_threshold,
                    "grounding_threshold": self.grounding_threshold
                },
                "explanation": (
                    f"Enumerated {count} discrete instances of '{cat_name}' using open-vocabulary Grounding DINO with NMS deduplication."
                )
            }
        except Exception as e:
            print(f"Warning: Grounding DINO counting failed ({e}). Falling back to heuristic.")
            return self._heuristic_ground_feature(query, observation, change_mask, self.counting_threshold)

    def _heuristic_ground_feature(
        self,
        query: str,
        observation: UploadedObservation,
        change_mask: Optional[np.ndarray] = None,
        threshold_override: Optional[float] = None
    ) -> Dict[str, Any]:
        """Preserved heuristic contrast/spectral implementation."""
        is_counting = self.is_counting_query(query)
        active_threshold = threshold_override if threshold_override is not None else (
            self.counting_threshold if is_counting else self.grounding_threshold
        )
        applied_regime = "counting_calibrated" if is_counting else "grounding_default"

        arr = observation.load_as_array()
        h, w = arr.shape[:2]
        query_lower = query.lower()

        r = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        b = arr[:, :, 2].astype(np.float32)

        target_entity = "unspecified_feature"
        if change_mask is not None and any(w in query_lower for w in ["change", "altered", "modified", "blast", "damage"]):
            binary_mask = (change_mask > 0).astype(np.uint8)
            target_entity = "surface_alteration"
        elif any(w in query_lower for w in ["water", "lake", "river", "ocean", "sea", "harbor", "basin"]):
            darkness = (r + g + b) / 3.0
            binary_mask = ((darkness < 45.0) & (b >= r)).astype(np.uint8)
            target_entity = "water_body"
        elif any(w in query_lower for w in ["vegetation", "forest", "crop", "farmland", "trees", "green"]):
            greenness = (g - r) / (g + r + 1e-5)
            binary_mask = (greenness > 0.12).astype(np.uint8)
            target_entity = "vegetation"
        else:
            darkness = (r + g + b) / 3.0
            binary_mask = (darkness > 165.0).astype(np.uint8)
            target_entity = "built_structures"

        min_component_area = 48 if active_threshold >= 0.30 else 32
        max_boxes = 6 if active_threshold >= 0.35 else 8
        bboxes = self._extract_connected_bboxes(binary_mask, min_area=min_component_area, max_boxes=max_boxes)

        pil_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(pil_img)

        grounded_boxes = []
        for i, box in enumerate(bboxes):
            ymin, xmin, ymax, xmax = box
            box_area = (ymax - ymin) * (xmax - xmin)
            density = float(np.mean(binary_mask[ymin:ymax, xmin:xmax]))
            conf = min(0.98, max(0.45, density * 1.1))

            for offset in range(2):
                draw.rectangle([xmin - offset, ymin - offset, xmax + offset, ymax + offset], outline=(0, 255, 255))

            grounded_boxes.append({
                "box_id": f"box_{i+1}",
                "coordinates": [int(ymin), int(xmin), int(ymax), int(xmax)],
                "area_pixels": int(box_area),
                "confidence": round(conf, 3),
                "label": f"{target_entity} #{i+1}"
            })

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        overlay_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

        explanation = (
            f"Successfully localized {len(grounded_boxes)} candidate regions corresponding to '{target_entity}'. "
            f"Spatial bounding boxes and region confidence scores have been generated."
        )
        if is_counting:
            explanation += f" Object counting mode applied calibrated threshold tau = {active_threshold:.2f}."

        return {
            "status": "SUCCESS",
            "task": "VISUAL_GROUNDING",
            "query": query,
            "target_entity": target_entity,
            "is_counting_query": is_counting,
            "total_regions_localized": len(grounded_boxes),
            "object_count": len(grounded_boxes),
            "grounded_regions": grounded_boxes,
            "overlay_image": overlay_b64,
            "model_family": "SpectralHeuristicFallback",
            "provenance": "HEURISTIC_FALLBACK",
            "thresholds_applied": {
                "active_threshold": active_threshold,
                "applied_regime": applied_regime,
                "counting_threshold": self.counting_threshold,
                "grounding_threshold": self.grounding_threshold
            },
            "explanation": explanation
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

        merged = []
        for b in boxes:
            matched = False
            for m in merged:
                if not (b[2] < m[0] or b[0] > m[2] or b[3] < m[1] or b[1] > m[3]):
                    m[0] = min(m[0], b[0])
                    m[1] = min(m[1], b[1])
                    m[2] = max(m[2], b[2])
                    m[3] = max(m[3], b[3])
                    matched = True
                    break
            if not matched:
                merged.append(b)

        merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

        total_img_area = h * w
        valid_boxes = []
        for b in merged:
            bh = b[2] - b[0]
            bw = b[3] - b[1]
            b_area = bh * bw
            ar = max(bh, bw) / max(1, min(bh, bw))
            if b_area <= 0.55 * total_img_area and ar <= 4.0:
                valid_boxes.append(b)

        return (valid_boxes if valid_boxes else merged)[:max_boxes]


# Backward-compatible alias
UnifiedGroundingSpecialist = TextGuidedGroundingSpecialist
