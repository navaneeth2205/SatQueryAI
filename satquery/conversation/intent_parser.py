"""
SatQuery AI v2.0 - Natural Language Question Interpretation Pipeline (Specialist 1).

Converts ordinary natural language into structured AnalyticalRequest objects.
Maintains context across follow-up turns, resolves spatial references, and handles ambiguity.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from satquery.conversation.schema import AnalyticalRequest, SpatialSector
from satquery.conversation.session_manager import ConversationSession
from satquery.conversation.capabilities import CAPABILITY_REGISTRY, get_capability
from satquery.v2.specialists.router import TaskRouterV2


# Directional patterns
SPATIAL_PATTERNS = [
    (r'\b(north|northern|top|upper)\b', SpatialSector.NORTH),
    (r'\b(south|southern|bottom|lower)\b', SpatialSector.SOUTH),
    (r'\b(east|eastern|right)\b', SpatialSector.EAST),
    (r'\b(west|western|left)\b', SpatialSector.WEST),
    (r'\b(center|central|middle)\b', SpatialSector.CENTER),
    (r'\b(north-?east|top-?right)\b', SpatialSector.NORTH_EAST),
    (r'\b(north-?west|top-?left)\b', SpatialSector.NORTH_WEST),
    (r'\b(south-?east|bottom-?right)\b', SpatialSector.SOUTH_EAST),
    (r'\b(south-?west|bottom-?left)\b', SpatialSector.SOUTH_WEST),
]

# Measurement query patterns
MEASUREMENT_PATTERNS = [
    (r'\b(how much|how many|area|size|hectares?|acres?|square|sq km|km2|percentage|extent)\b', "area"),
    (r'\b(count|number of clusters?|how many regions?)\b', "count"),
    (r'\b(dimensions?|resolution|bands?|channels?|metadata|pixel size)\b', "diagnostics")
]

# Unsupported query markers
UNSUPPORTED_PATTERNS = [
    (r'\b(3d|three dimensional|elevation|height of building|dsm|dtm)\b', "3D_ELEVATION_RECONSTRUCTION"),
    (r'\b(person|people|car|cars|vehicle|vehicles|license plate|pedestrian)\b', "VEHICLE_PERSON_TRACKING"),
    (r'\b(weather|forecast|rain tomorrow|temperature|meteorolog)\b', "REALTIME_WEATHER_FORECASTING"),
]


class IntentParser:
    """Interprets user natural-language questions in dialogue context."""

    def __init__(self, router: Optional[TaskRouterV2] = None):
        self.router = router if router else TaskRouterV2.load()

    def parse(self, query: str, session: ConversationSession) -> AnalyticalRequest:
        q_lower = query.lower().strip()
        trace = [f"Interpreting query: \"{query}\""]

        # 1. Check for Unsupported Capabilities First
        for pattern, unsupp_task in UNSUPPORTED_PATTERNS:
            if re.search(pattern, q_lower):
                trace.append(f"Detected query matching unsupported task specification: {unsupp_task}")
                return AnalyticalRequest(
                    raw_query=query,
                    task_id=unsupp_task,
                    target_observation="single",
                    reasoning_trace=trace
                )

        # 2. Extract Spatial Sector if referenced
        detected_sector = SpatialSector.ALL
        for pattern, sector in SPATIAL_PATTERNS:
            if re.search(pattern, q_lower):
                detected_sector = sector
                trace.append(f"Identified spatial sector restriction: {sector.value}")
                break

        # 3. Check for Follow-Up and Measurement References
        has_prior_result = session.latest_result is not None
        is_measurement_query = False
        measurement_type = None

        for pattern, m_type in MEASUREMENT_PATTERNS:
            if re.search(pattern, q_lower):
                is_measurement_query = True
                measurement_type = m_type
                break

        # Check if query is an explicit follow-up to previous analytical result
        is_follow_up = False
        follow_up_cues = ["why", "where", "how much", "what about", "and in the", "tell me more", "the change", "the classes", "that area", "this change"]
        if has_prior_result and any(cue in q_lower for cue in follow_up_cues):
            is_follow_up = True
            trace.append("Detected contextual follow-up referencing previous turn results.")

        # If user asks "How much area changed?" or "What changed in the north?"
        if has_prior_result and ("change" in q_lower or is_measurement_query or detected_sector != SpatialSector.ALL):
            prior_task = session.latest_result.get("task", "") or session.latest_result.get("source_task", "")
            if prior_task in ("CHANGE_DETECTION", "AREA_MEASUREMENT"):
                trace.append("Routing to CHANGE_DETECTION follow-up analysis on existing verified change mask.")
                return AnalyticalRequest(
                    raw_query=query,
                    task_id="AREA_MEASUREMENT" if measurement_type == "area" else "CHANGE_DETECTION",
                    target_observation="previous_result",
                    spatial_sector=detected_sector,
                    requested_measurement=measurement_type,
                    is_follow_up=True,
                    reasoning_trace=trace
                )

        # 4. Check for Ambiguous Vague Queries Needing Clarification
        ambiguous_cues = ["analyze this", "what is this", "tell me about it", "help", "inspect", "check this"]
        if q_lower in ambiguous_cues or len(q_lower.split()) <= 2:
            t1, t2 = session.get_pair()
            if t1 and t2:
                clarif_msg = "You have uploaded a before-and-after pair. Would you like to detect surface changes, analyze land cover, or inspect image quality?"
                options = ["Detect surface changes between both dates", "Analyze land cover classes on Image 1", "Inspect image metadata and quality"]
            elif session.has_images():
                clarif_msg = "Would you like to identify land cover biomes, calculate regional surface areas, or inspect image resolution?"
                options = ["Identify land-cover classes and biomes", "Calculate surface area", "Inspect image quality and metadata"]
            else:
                clarif_msg = "Please upload a satellite image or before-and-after pair to begin analysis."
                options = ["Upload a satellite image", "Upload a temporal before/after pair"]

            trace.append("Triggered clarification request due to under-specified query intent.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="CLARIFICATION_REQUIRED",
                target_observation="single",
                requires_clarification=True,
                clarification_message=clarif_msg,
                clarification_options=options,
                reasoning_trace=trace
            )

        # 5. Check for Visual Grounding Queries
        if re.search(r'\b(where is|locate|box|find the|show me where|pinpoint|bounding box)\b', q_lower):
            trace.append("Identified text-guided visual grounding query.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="VISUAL_GROUNDING",
                target_observation="single",
                spatial_sector=detected_sector,
                is_follow_up=is_follow_up,
                confidence=0.92,
                reasoning_trace=trace
            )

        # 6. Check for Scene Captioning Queries
        if re.search(r'\b(caption|describe the scene|describe this image|summary of the image|scene description|overview of the image)\b', q_lower):
            trace.append("Identified remote-sensing scene description/captioning query.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="SCENE_CAPTIONING",
                target_observation="single",
                spatial_sector=detected_sector,
                is_follow_up=is_follow_up,
                confidence=0.95,
                reasoning_trace=trace
            )

        # 7. Check for Single-Image VQA Factual Presence Queries
        if re.search(r'\b(is there|are there|does this contain|do we see|presence of)\b', q_lower) and not any(w in q_lower for w in ["change", "different", "difference"]):
            trace.append("Identified single-image factual presence VQA query.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="SINGLE_IMAGE_VQA",
                target_observation="single",
                spatial_sector=detected_sector,
                is_follow_up=is_follow_up,
                confidence=0.90,
                reasoning_trace=trace
            )

        # 8. Route via v2.0 Intent Router
        route = self.router.predict(query)
        task_str = route.task
        trace.append(f"v2.0 Intent Router assigned primary task '{task_str}' with {route.confidence*100:.1f}% confidence.")

        # Target observation binding
        t1, t2 = session.get_pair()
        if task_str == "CHANGE_DETECTION":
            target_obs = "pair" if (t1 and t2) else "t1"
        else:
            target_obs = "single"

        return AnalyticalRequest(
            raw_query=query,
            task_id=task_str,
            target_observation=target_obs,
            spatial_sector=detected_sector,
            requested_measurement=measurement_type,
            is_follow_up=is_follow_up,
            confidence=route.confidence,
            reasoning_trace=trace
        )
