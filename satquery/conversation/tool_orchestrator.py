"""
SatQuery AI v2.0 - Analytical Tool & Capability Orchestrator (Specialist 5).

Dispatches structured requests to:
- Educational Concept Reasoning Engine
- Contextual Follow-up & Rationale Explainer
- ChangeDetectionV2 (Siamese ResNet-18 U-Net + 3-Way TTA)
- LandCoverClassifierV2 (Class-Weighted LightGBM + 488 Pyramids)
- Rigorous Area & Geospatial Integrator
- Spatial Sector & Region Filtering Engine
- Raster Diagnostic Engine
- RemoteSensingVQASpecialist
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from satquery.conversation.schema import AnalyticalRequest, SpatialSector
from satquery.conversation.session_manager import ConversationSession
from satquery.conversation.capabilities import get_capability
from satquery.v2.specialists.change_detection import ChangeDetectionV2
from satquery.v2.specialists.land_cover import LandCoverClassifierV2
from satquery.v2.specialists.vqa_captioning import RemoteSensingVQASpecialist
from satquery.v2.specialists.grounding import TextGuidedGroundingSpecialist


class ToolOrchestrator:
    """Executes verified specialist tools, contextual reasoning, and spatial computations."""

    def __init__(
        self,
        cd_specialist: Optional[ChangeDetectionV2] = None,
        lc_specialist: Optional[LandCoverClassifierV2] = None,
        vqa_specialist: Optional[RemoteSensingVQASpecialist] = None,
        grounding_specialist: Optional[TextGuidedGroundingSpecialist] = None
    ):
        self.cd_specialist = cd_specialist if cd_specialist else ChangeDetectionV2()
        self.lc_specialist = lc_specialist if lc_specialist else LandCoverClassifierV2()
        self.vqa_specialist = vqa_specialist if vqa_specialist else RemoteSensingVQASpecialist(self.lc_specialist)
        self.grounding_specialist = grounding_specialist if grounding_specialist else TextGuidedGroundingSpecialist()

    def execute(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        """
        Execute real model inference or geospatial computation based on request.
        """
        task = request.task_id.upper()
        cap = get_capability(task)

        # 1. Handle Unsupported Capabilities Immediately
        if cap and not cap.is_supported:
            return {
                "status": "UNSUPPORTED_CAPABILITY",
                "task": task,
                "display_name": cap.display_name,
                "explanation": (
                    f"The requested capability '{cap.display_name}' is currently unsupported in SatQuery AI. "
                    f"{cap.known_limitations[0]} "
                    f"{cap.suggested_alternatives or ''}"
                ),
                "is_supported": False
            }

        # 2. Educational Remote Sensing Concepts (No image required)
        if task == "EDUCATIONAL_CONCEPT":
            return self._execute_educational_concept(request, session)

        # 3. Contextual Follow-Up Explanations
        elif task == "EXPLAIN_CHANGE_MECHANISM":
            return self._execute_explain_mechanism(request, session)

        elif task == "EXPLAIN_HIGHLIGHTED_REGION":
            return self._execute_explain_highlighted_region(request, session)

        elif task == "SIMPLIFY_EXPLANATION":
            return self._execute_simplify_explanation(request, session)

        elif task == "ASSESS_RELIABILITY":
            return self._execute_assess_reliability(request, session)

        elif task == "SPATIAL_FOLLOW_UP":
            return self._execute_spatial_follow_up(request, session)

        # 4. Change Detection Execution
        elif task == "CHANGE_DETECTION":
            return self._execute_change_detection(request, session)

        # 5. Land Cover Classification Execution
        elif task in ("LAND_COVER_CLASSIFICATION", "OPTICAL_SAR_FUSION"):
            return self._execute_land_cover(request, session)

        # 6. Area & Measurement Calculation
        elif task == "AREA_MEASUREMENT":
            return self._execute_area_measurement(request, session)

        # 7. Image Diagnostics Execution
        elif task == "IMAGE_DIAGNOSTICS":
            return self._execute_diagnostics(request, session)

        # 8. Single-Image VQA Execution
        elif task == "SINGLE_IMAGE_VQA":
            return self._execute_vqa(request, session)

        # 9. Scene Captioning Execution
        elif task == "SCENE_CAPTIONING":
            return self._execute_captioning(request, session)

        # 10. Text-Guided Visual Grounding Execution
        elif task == "VISUAL_GROUNDING":
            return self._execute_grounding(request, session)

        # 11. Object Counting Execution
        elif task == "OBJECT_COUNTING":
            return self._execute_counting(request, session)

        # Default fallback to visual semantic inspection
        return {
            "status": "GENERAL_INSPECTION",
            "task": task,
            "query": request.raw_query,
            "has_images": session.has_images(),
            "message": "General observation inspection executed."
        }

    def _execute_educational_concept(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        concept_key = request.requested_measurement or "general"
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t1 or t2
        return {
            "status": "SUCCESS",
            "task": "EDUCATIONAL_CONCEPT",
            "concept": concept_key,
            "query": request.raw_query,
            "has_mounted_image": obs is not None,
            "image_name": obs.original_name if obs else None
        }

    def _execute_explain_mechanism(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        latest = session.latest_result or {}
        return {
            "status": "SUCCESS",
            "task": "EXPLAIN_CHANGE_MECHANISM",
            "query": request.raw_query,
            "latest_result": latest,
            "has_prior_result": bool(session.latest_result)
        }

    def _execute_explain_highlighted_region(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        latest = session.latest_result or {}
        bboxes = latest.get("bounding_boxes", [])
        clusters = latest.get("num_clusters", len(bboxes))
        sector = latest.get("sector", "all")
        pct = latest.get("change_percentage", 0.0)
        return {
            "status": "SUCCESS",
            "task": "EXPLAIN_HIGHLIGHTED_REGION",
            "query": request.raw_query,
            "num_clusters": clusters,
            "bounding_boxes": bboxes,
            "sector": sector,
            "change_percentage": pct,
            "has_prior_result": bool(session.latest_result)
        }

    def _execute_simplify_explanation(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        latest = session.latest_result or {}
        last_turn = session.turns[-1] if session.turns else None
        return {
            "status": "SUCCESS",
            "task": "SIMPLIFY_EXPLANATION",
            "query": request.raw_query,
            "last_response": last_turn.assistant_response if last_turn else None,
            "latest_result": latest,
            "has_prior_result": bool(session.latest_result)
        }

    def _execute_assess_reliability(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        latest = session.latest_result or {}
        t1, t2 = session.get_pair()
        gsd = (t1.gsd_meters if t1 else None) or (t2.gsd_meters if t2 else None)
        return {
            "status": "SUCCESS",
            "task": "ASSESS_RELIABILITY",
            "query": request.raw_query,
            "model_family": latest.get("model_family", "SiameseResNet18UNet_scSE_TTA_v2"),
            "gsd_meters": gsd,
            "decision_threshold": 0.45,
            "has_prior_result": bool(session.latest_result)
        }

    def _execute_spatial_follow_up(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        # Filter existing change detection or land cover result by spatial sector
        res = self._execute_change_detection(request, session)
        res["task"] = "SPATIAL_FOLLOW_UP"
        return res

    def _execute_change_detection(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        if not t1 or not t2:
            # Check if user uploaded single image
            single = session.get_image("single")
            if single:
                return {
                    "status": "INCOMPLETE_INPUT",
                    "task": "CHANGE_DETECTION",
                    "error_message": (
                        "Surface change detection requires a bi-temporal pair (both a 'Before' and 'After' image). "
                        "You currently have only a single observation uploaded. Please mount a second comparison image in Observation T2."
                    )
                }
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "CHANGE_DETECTION",
                "error_message": "Please mount a before-and-after satellite image pair in the Observation Dock to perform change detection."
            }

        # Check if reusing previous change detection mask
        if request.target_observation == "previous_result" and session.latest_result and "binary_mask" in session.latest_result:
            binary_mask = session.latest_result["binary_mask"]
            bboxes = session.latest_result.get("bounding_boxes", [])
            change_fraction = session.latest_result.get("change_fraction", float(binary_mask.sum()) / max(1, binary_mask.size))
        else:
            # Load arrays and run Champion CD2 (3-Way TTA Siamese ResNet-18)
            arr1 = t1.load_as_array()
            arr2 = t2.load_as_array()
            spec_result = self.cd_specialist.predict({"t1": arr1, "t2": arr2})
            meta = spec_result.execution_metadata
            binary_mask = meta["binary_mask"]
            bboxes = meta["bounding_boxes"]
            change_fraction = meta["change_fraction"]

        # If spatial sector requested (e.g. "What changed in the north?")
        sector = request.spatial_sector
        h, w = binary_mask.shape
        filtered_bboxes = []
        
        if sector != SpatialSector.ALL:
            sector_mask = np.zeros_like(binary_mask, dtype=bool)
            if sector == SpatialSector.NORTH:
                sector_mask[: h // 2, :] = True
            elif sector == SpatialSector.SOUTH:
                sector_mask[h // 2 :, :] = True
            elif sector == SpatialSector.WEST:
                sector_mask[:, : w // 2] = True
            elif sector == SpatialSector.EAST:
                sector_mask[:, w // 2 :] = True
            elif sector == SpatialSector.CENTER:
                sector_mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
            elif sector == SpatialSector.NORTH_EAST:
                sector_mask[: h // 2, w // 2 :] = True
            elif sector == SpatialSector.NORTH_WEST:
                sector_mask[: h // 2, : w // 2] = True
            elif sector == SpatialSector.SOUTH_EAST:
                sector_mask[h // 2 :, w // 2 :] = True
            elif sector == SpatialSector.SOUTH_WEST:
                sector_mask[h // 2 :, : w // 2] = True

            sector_change_pixels = int(np.logical_and(binary_mask, sector_mask).sum())
            sector_total_pixels = int(sector_mask.sum())
            sector_change_pct = (sector_change_pixels / max(1, sector_total_pixels)) * 100.0
            
            for b in bboxes:
                ymin, xmin, ymax, xmax = b
                cy, cx = (ymin + ymax) // 2, (xmin + xmax) // 2
                if sector_mask[cy, cx]:
                    filtered_bboxes.append(b)
        else:
            sector_change_pixels = int(binary_mask.sum())
            sector_total_pixels = int(binary_mask.size)
            sector_change_pct = change_fraction * 100.0
            filtered_bboxes = bboxes

        # Check GSD for metric area calculation
        gsd = t1.gsd_meters or t2.gsd_meters
        area_calc = None
        if gsd and gsd > 0:
            m2 = sector_change_pixels * (gsd ** 2)
            hectares = m2 / 10000.0
            sq_km = m2 / 1000000.0
            area_calc = {
                "gsd_meters": gsd,
                "area_m2": round(m2, 2),
                "hectares": round(hectares, 3),
                "sq_km": round(sq_km, 4)
            }

        return {
            "status": "SUCCESS",
            "task": "CHANGE_DETECTION",
            "model_family": "SiameseResNet18UNet_scSE_TTA_v2",
            "sector": sector.value,
            "change_pixels": sector_change_pixels,
            "total_pixels": sector_total_pixels,
            "change_percentage": round(sector_change_pct, 3),
            "num_clusters": len(filtered_bboxes),
            "bounding_boxes": filtered_bboxes,
            "binary_mask": binary_mask,
            "area_metrics": area_calc,
            "has_significant_change": sector_change_pct > 0.05
        }

    def _execute_land_cover(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        # Support both direct feature vectors and uploaded image arrays
        bound_feats = getattr(session, "bound_features", None)
        obs = session.get_image("single") or session.get_image("t1") or session.get_image("t2")
        
        if bound_feats is not None:
            features = np.asarray(bound_feats, dtype=np.float32)
            if features.ndim == 1:
                features = features.reshape(1, -1)
            w, h = 120, 120
            obs_id = getattr(session, "bound_features_id", "feature_vector_0")
        elif obs:
            arr = obs.load_as_array()
            h, w = arr.shape[:2]
            obs_id = obs.observation_id

            # Extract deterministic channel pyramid statistics for the 488-feature space
            features = np.zeros((1, 488), dtype=np.float32)
            r = arr[:, :, 0].astype(np.float32)
            g = arr[:, :, 1].astype(np.float32)
            b = arr[:, :, 2].astype(np.float32)

            # Populate core spectral indicators
            features[0, 0:3] = [r.mean(), g.mean(), b.mean()]
            features[0, 3:6] = [r.std(), g.std(), b.std()]
            greenness = (g - r) / (g + r + 1e-5)
            features[0, 6] = greenness.mean()
            features[0, 7] = greenness.std()
        else:
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "LAND_COVER_CLASSIFICATION",
                "error_message": "Please mount a satellite observation in the Observation Dock to classify surface biomes."
            }

        # Run Champion LC1 (Class-Weighted LightGBM)
        spec_res = self.lc_specialist.predict(features)
        
        # Sort classes by probability
        probs = spec_res.probabilities
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        detected_classes = list(spec_res.predictions)

        # Ensure prominent co-occurring biomes (prob >= 0.20) are reported in multi-label output
        for cls_name, prob in sorted_probs:
            if prob >= 0.20 and cls_name not in detected_classes:
                detected_classes.append(cls_name)

        return {
            "status": "SUCCESS",
            "task": "LAND_COVER_CLASSIFICATION",
            "model_family": "LightGBM_ClassWeighted_v2",
            "detected_classes": detected_classes,
            "all_probabilities": {k: round(v, 4) for k, v in sorted_probs},
            "top_classes": [k for k, v in sorted_probs[:4]],
            "observation_id": obs_id,
            "dimensions": f"{w}x{h} pixels"
        }

    def _execute_area_measurement(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        # If no previous change detection mask, but bitemporal pair is mounted, execute change detection first
        t1, t2 = session.get_pair()
        if not session.latest_result or session.latest_result.get("task") not in ("CHANGE_DETECTION", "AREA_MEASUREMENT"):
            if t1 and t2:
                cd_res = self._execute_change_detection(request, session)
                if cd_res.get("status") == "SUCCESS":
                    session.latest_result = cd_res

        # If previous result was Change Detection, compute area on change mask
        if session.latest_result and session.latest_result.get("task") in ("CHANGE_DETECTION", "AREA_MEASUREMENT"):
            cd_res = session.latest_result
            change_pixels = cd_res.get("change_pixels", 0)
            total_pixels = cd_res.get("total_pixels", 1)
            pct = cd_res.get("change_percentage", 0.0)
            area_m = cd_res.get("area_metrics")

            gsd = (t1.gsd_meters if t1 else None) or (t2.gsd_meters if t2 else None)

            if not area_m and gsd and gsd > 0:
                m2 = change_pixels * (gsd ** 2)
                area_m = {
                    "gsd_meters": gsd,
                    "area_m2": round(m2, 2),
                    "hectares": round(m2 / 10000.0, 3),
                    "sq_km": round(m2 / 1000000.0, 4)
                }

            return {
                "status": "SUCCESS",
                "task": "AREA_MEASUREMENT",
                "source_task": "CHANGE_DETECTION",
                "change_pixels": change_pixels,
                "total_pixels": total_pixels,
                "percentage": pct,
                "gsd_meters": gsd,
                "area_metrics": area_m,
                "explanation_needed": gsd is None
            }

        return {
            "status": "NO_PREVIOUS_MASK",
            "task": "AREA_MEASUREMENT",
            "error_message": "To measure changed area, please first run change detection on a before-and-after pair."
        }

    def _execute_diagnostics(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t1 or t2
        if not obs:
            return {"status": "NO_IMAGES_UPLOADED", "task": "IMAGE_DIAGNOSTICS"}

        arr = obs.load_as_array()
        return {
            "status": "SUCCESS",
            "task": "IMAGE_DIAGNOSTICS",
            "filename": obs.original_name,
            "width": obs.width,
            "height": obs.height,
            "channels": obs.channels,
            "modality": obs.modality.value,
            "gsd_meters": obs.gsd_meters,
            "nodata_fraction": obs.nodata_fraction,
            "mean_pixel_value": round(float(arr.mean()), 2),
            "std_pixel_value": round(float(arr.std()), 2)
        }

    def _execute_vqa(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t1 or t2
        if not obs:
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "SINGLE_IMAGE_VQA",
                "error_message": "Please mount a satellite observation in the Observation Dock to answer questions about surface features."
            }
        return self.vqa_specialist.answer_question(request.raw_query, obs)

    def _execute_captioning(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t1 or t2
        if not obs:
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "SCENE_CAPTIONING",
                "error_message": "Please mount a satellite observation in the Observation Dock to generate a scene caption."
            }
        cap_res = self.vqa_specialist.generate_caption(obs)
        return {
            "status": "SUCCESS",
            "task": "SCENE_CAPTIONING",
            "caption": cap_res["caption"],
            "dimensions": cap_res["dimensions"],
            "metrics": cap_res["metrics"]
        }

    def _execute_grounding(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t2 or t1
        if not obs:
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "VISUAL_GROUNDING",
                "error_message": "Please mount a satellite observation in the Observation Dock to localize geographic features."
            }
        change_mask = None
        if session.latest_result and "binary_mask" in session.latest_result:
            change_mask = session.latest_result["binary_mask"]
        return self.grounding_specialist.ground_feature(request.raw_query, obs, change_mask=change_mask)

    def _execute_counting(
        self,
        request: AnalyticalRequest,
        session: ConversationSession
    ) -> Dict[str, Any]:
        t1, t2 = session.get_pair()
        obs = session.get_image("single") or t2 or t1
        if not obs:
            return {
                "status": "NO_IMAGES_UPLOADED",
                "task": "OBJECT_COUNTING",
                "error_message": "Please mount a satellite observation in the Observation Dock to count features."
            }
        # Check neural counting feature flag
        enable_neural_counting = os.environ.get("SATQUERY_ENABLE_NEURAL_COUNTING", "1") != "0"

        # Check if query is relational/comparative question (e.g. "is the number of X equal to Y?", "are there more X than Y?")
        q_lower = request.raw_query.lower()
        is_comparative = any(k in q_lower for k in ["equal to", "more than", "less than", "greater than", "fewer than"])

        if is_comparative:
            # Comparative quantification belongs to VQA reasoning
            vqa_res = self.vqa_specialist.answer_question(request.raw_query, obs)
            vqa_res["task"] = "OBJECT_COUNTING"
            return vqa_res

        # Explicit discrete & continuous object counting: route directly to grounding specialist
        ground_res = self.grounding_specialist.count_objects(request.raw_query, obs)
        if ground_res.get("status") == "SUCCESS":
            ground_res["task"] = "OBJECT_COUNTING"
            cnt = ground_res.get("object_count", 0)
            feat = ground_res.get("target_entity") or ground_res.get("feature", "feature")
            ground_res["answer"] = ground_res.get("answer") or f"Detected {cnt} {feat} instance(s) matching your query."
            return ground_res

        # Fallback if status not SUCCESS
        vqa_res = self.vqa_specialist.answer_question(request.raw_query, obs)
        vqa_res["task"] = "OBJECT_COUNTING"
        return vqa_res
