"""
SatQuery AI v2.0 - Natural Language Question Interpretation Pipeline (Specialist 1).

Converts ordinary natural language into structured AnalyticalRequest objects.
Maintains context across follow-up turns, resolves spatial references, handles ambiguity,
and distinguishes between educational concepts, analytical tasks, and follow-ups.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from satquery.conversation.schema import AnalyticalRequest, SpatialSector
from satquery.conversation.session_manager import ConversationSession
from satquery.conversation.capabilities import CAPABILITY_REGISTRY, get_capability
from satquery.v2.specialists.router import TaskRouterV2


# Directional spatial patterns
SPATIAL_PATTERNS = [
    (r'\b(north-?east|top-?right)\b', SpatialSector.NORTH_EAST),
    (r'\b(north-?west|top-?left)\b', SpatialSector.NORTH_WEST),
    (r'\b(south-?east|bottom-?right)\b', SpatialSector.SOUTH_EAST),
    (r'\b(south-?west|bottom-?left)\b', SpatialSector.SOUTH_WEST),
    (r'\b(north|northern|top|upper)\b', SpatialSector.NORTH),
    (r'\b(south|southern|bottom|lower)\b', SpatialSector.SOUTH),
    (r'\b(east|eastern|right)\b', SpatialSector.EAST),
    (r'\b(west|western|left)\b', SpatialSector.WEST),
    (r'\b(center|central|middle)\b', SpatialSector.CENTER),
]

# Educational remote-sensing concept patterns (independent of mounted image)
EDUCATIONAL_PATTERNS = [
    (r'\b(what is|explain|define|tell me about)\s+(ndvi|normalized difference vegetation index)\b|\bwhat does ndvi mean\b', "ndvi"),
    (r'\b(what is|explain|define|tell me about)\s+(sar|synthetic aperture radar|radar imagery)\b|\bhow does sar work\b', "sar"),
    (r'\b(difference between|compare|how does\s+(sar|optical|radar)\s+differ)\s*(from\s+(optical|sar|radar)|and\s+(optical|sar|radar)|vs\.?\s+(optical|sar|radar)|with\s+(optical|sar|radar))?\b|\boptical vs radar\b|\bhow does sar differ\b|\bcompare optical (reflectance )?with radar\b', "optical_vs_sar"),
    (r'\b(why|purpose of|explain the purpose of)\s+(compare|comparing|bitemporal|temporal)\b|\bwhy\s+(do we\s+)?(compare|perform)\s+bitemporal\b|\bwhy bitemporal\b', "bitemporal_why"),
    (r'\b(what is|explain|define|tell me about)\s+(gsd|ground sampling distance|spatial resolution)\b|\bwhat does gsd mean\b', "gsd"),
    (r'\b(what is|explain|define|tell me about)\s+(false colou?r|false colou?r nir|color composite|false colou?r nir composite)\b', "false_color"),
    (r'\b(what is|explain|define)\s+(co-?registration|image alignment)\b|\bwhy is co-?registration\b', "coregistration"),
    (r'\b(what is|explain|define)\s+(scse|squeeze and excitation|attention mechanism)\b', "scse"),
    (r'\b(what is|explain|define|tell me about|explain what)\s+(.*?\b)?(radar\s+)?backscatter\b|\bwhat does (.*?\b)?(radar\s+)?backscatter mean\b', "backscatter"),
]

# Contextual follow-up reasoning patterns (active when session has prior analytical results)
FOLLOW_UP_REASONING_PATTERNS = [
    (r'\b(why did (the system|you|it) (identify|mark|flag)|why is this (a )?change|why did that happen|why is (this|that) (marked|red)|cause of change|why (was|is) that (region|area) (marked|flagged)|explain why that (region|area) was (marked|flagged|identified))\b', "EXPLAIN_CHANGE_MECHANISM"),
    (r'\b(explain (the )?(highlighted|red) region|what is the (highlighted|red) (region|area)|tell me about the (highlighted|red) (region|area)|what are the highlighted areas?)\b', "EXPLAIN_HIGHLIGHTED_REGION"),
    (r'\b(explain (that )?in simpler words?|in simple terms?|simplify (that|this|the explanation)?|plain english|for a beginner|for an ordinary person|simpler explanation)\b', "SIMPLIFY_EXPLANATION"),
    (r'\b(how reliable|is this result reliable|is it reliable|how accurate|confidence of this result|can i trust this|reliability of this result|is this (classification|result) trustworthy|trustworthy)\b', "ASSESS_RELIABILITY"),
]

# Measurement query patterns
MEASUREMENT_PATTERNS = [
    (r'\b(how much( total)? area|how many hectares?|acres?|square (meters?|km|kilometers?)|sq km|km2|extent of change|area of change|area of the (detected|altered|modified)|total area|surface area|area in hectares|changed area|changed hectares)\b', "area"),
    (r'\b(count|number of clusters?|how many regions?|cluster count|how many|what is the number of|is the number of)\b', "count"),
    (r'\b(dimensions?|resolution|bands?|channels?|metadata|pixel size)\b', "diagnostics")
]

# Unsupported query markers (truthful rejection with physical justifications)
UNSUPPORTED_PATTERNS = [
    (r'\b(3d|three\s+dimensional|elevation|height of building|building heights?|dsm|dtm|surface\s+mesh|elevation\s+profile)\b', "3D_ELEVATION_RECONSTRUCTION"),
    (r'\b(track|tracking|speed|moving|live\s+traffic)\s+(car|cars|vehicle|vehicles|person|people|pedestrian|traffic)\b|\b(traffic\s+tracking|pedestrian\s+tracking|pedestrian\s+traffic|license\s+plate)\b|\btrack\s+real-time\b', "VEHICLE_PERSON_TRACKING"),
    (r'\b(weather|forecast|rain tomorrow|rainfall|temperature|meteorolog)\b', "REALTIME_WEATHER_FORECASTING"),
]

# General image questions
GENERAL_IMAGE_PATTERNS = [
    (r'\b(what is visible|what do you see|what can you see|describe (this|the) (satellite )?image|describe (the )?scene|overview of (the|this) (image|scene)|summary of (the|this) image|caption the image)\b', "SCENE_CAPTIONING"),
    (r'\b(is there vegetation|are there trees|is there forest|is vegetation present|vegetation in this region|do you see vegetation)\b', "VEGETATION_PRESENCE"),
    (r'\b(is there water|can you identify water|are there water bodies|is water present|identify water bodies|do you see water)\b', "WATER_PRESENCE"),
    (r'\b(are there buildings|is there urban|built-up|infrastructure present|city structures)\b', "URBAN_PRESENCE"),
    (r'\b(what type of land cover|what land cover classes|what biomes|classify (the )?land cover|classify surface types)\b', "LAND_COVER_CLASSIFICATION"),
]


class IntentParser:
    """Interprets user natural-language questions in dialogue context."""

    def __init__(self, router: Optional[TaskRouterV2] = None):
        self.router = router if router else TaskRouterV2.load()

    def parse(self, query: str, session: ConversationSession) -> AnalyticalRequest:
        q_lower = query.lower().strip()
        trace = [f"Interpreting query: \"{query}\""]

        # ---------------------------------------------------------------------
        # 1. Check for Unsupported Capabilities First
        # ---------------------------------------------------------------------
        for pattern, unsupp_task in UNSUPPORTED_PATTERNS:
            if re.search(pattern, q_lower):
                trace.append(f"Detected query matching unsupported task specification: {unsupp_task}")
                return AnalyticalRequest(
                    raw_query=query,
                    task_id=unsupp_task,
                    target_observation="single",
                    reasoning_trace=trace
                )

        # ---------------------------------------------------------------------
        # 2. Check for General Remote Sensing Educational Concepts
        # ---------------------------------------------------------------------
        for pattern, concept_key in EDUCATIONAL_PATTERNS:
            if re.search(pattern, q_lower):
                trace.append(f"Identified educational conceptual query regarding '{concept_key}'.")
                return AnalyticalRequest(
                    raw_query=query,
                    task_id="EDUCATIONAL_CONCEPT",
                    target_observation="single",
                    requested_measurement=concept_key,
                    is_follow_up=False,
                    confidence=0.98,
                    reasoning_trace=trace
                )

        # ---------------------------------------------------------------------
        # 3. Extract Spatial Sector if referenced
        # ---------------------------------------------------------------------
        detected_sector = SpatialSector.ALL
        for pattern, sector in SPATIAL_PATTERNS:
            if re.search(pattern, q_lower):
                detected_sector = sector
                trace.append(f"Identified spatial sector restriction: {sector.value}")
                break

        # ---------------------------------------------------------------------
        # 4. Check for Contextual Follow-Up Reasoning on Prior Results
        # ---------------------------------------------------------------------
        has_prior_result = session.latest_result is not None
        if has_prior_result:
            for pattern, task_name in FOLLOW_UP_REASONING_PATTERNS:
                if re.search(pattern, q_lower):
                    trace.append(f"Identified contextual reasoning follow-up: {task_name}")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id=task_name,
                        target_observation="previous_result",
                        spatial_sector=detected_sector,
                        is_follow_up=True,
                        confidence=0.95,
                        reasoning_trace=trace
                    )

        # ---------------------------------------------------------------------
        # 5. Check for Measurement Queries (Area, Count, Diagnostics)
        # ---------------------------------------------------------------------
        is_measurement_query = False
        measurement_type = None
        for pattern, m_type in MEASUREMENT_PATTERNS:
            if re.search(pattern, q_lower):
                is_measurement_query = True
                measurement_type = m_type
                break

        # Check for Area Measurement requests (either standalone or on temporal pair)
        if measurement_type == "area" or any(k in q_lower for k in ["hectare", "hectares", "surface area", "total area", "area of the", "area modified", "square kilometer", "sq km"]):
            trace.append("Routing to AREA_MEASUREMENT analytical specialist.")
            t1, t2 = session.get_pair()
            target_obs = "pair" if (t1 and t2) else ("previous_result" if has_prior_result else "single")
            return AnalyticalRequest(
                raw_query=query,
                task_id="AREA_MEASUREMENT",
                target_observation=target_obs,
                spatial_sector=detected_sector,
                requested_measurement="area",
                is_follow_up=has_prior_result,
                confidence=0.96,
                reasoning_trace=trace
            )

        # Check for Counting queries (standalone or follow-up)
        # If the query explicitly asks to locate/pinpoint features AND count, prioritize VISUAL_GROUNDING
        has_grounding_intent = bool(re.search(r'\b(where is|locate|box|find the|show me where|pinpoint|bounding box)\b', q_lower))
        if not has_grounding_intent and (measurement_type == "count" or any(k in q_lower for k in ["how many", "count the", "what is the number of", "is the number of"])):
            trace.append("Routing to OBJECT_COUNTING analytical specialist.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="OBJECT_COUNTING",
                target_observation="single",
                spatial_sector=detected_sector,
                requested_measurement="count",
                is_follow_up=has_prior_result,
                confidence=0.95,
                reasoning_trace=trace
            )

        # ---------------------------------------------------------------------
        # 6. Check for Spatial Sector Follow-Up (e.g. "What about the northern region?")
        # ---------------------------------------------------------------------
        if has_prior_result and detected_sector != SpatialSector.ALL:
            follow_cues = ["what about", "how about", "what changed in", "and in the", "check the", "look at", "specifically in", "what changed specifically in"]
            if any(cue in q_lower for cue in follow_cues) or len(q_lower.split()) <= 4:
                trace.append(f"Routing to SPATIAL_FOLLOW_UP for {detected_sector.value} sector.")
                return AnalyticalRequest(
                    raw_query=query,
                    task_id="SPATIAL_FOLLOW_UP",
                    target_observation="previous_result",
                    spatial_sector=detected_sector,
                    is_follow_up=True,
                    confidence=0.94,
                    reasoning_trace=trace
                )

        # ---------------------------------------------------------------------
        # 7. Check for General Image & Biophysical Queries
        # ---------------------------------------------------------------------
        for pattern, task_name in GENERAL_IMAGE_PATTERNS:
            if re.search(pattern, q_lower):
                if task_name == "SCENE_CAPTIONING":
                    trace.append("Identified remote-sensing scene description query.")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id="SCENE_CAPTIONING",
                        target_observation="single",
                        spatial_sector=detected_sector,
                        confidence=0.95,
                        reasoning_trace=trace
                    )
                elif task_name == "VEGETATION_PRESENCE":
                    trace.append("Identified single-image vegetation presence VQA query.")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id="SINGLE_IMAGE_VQA",
                        target_observation="single",
                        spatial_sector=detected_sector,
                        requested_measurement="vegetation",
                        confidence=0.93,
                        reasoning_trace=trace
                    )
                elif task_name == "WATER_PRESENCE":
                    trace.append("Identified single-image water presence VQA query.")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id="SINGLE_IMAGE_VQA",
                        target_observation="single",
                        spatial_sector=detected_sector,
                        requested_measurement="water",
                        confidence=0.93,
                        reasoning_trace=trace
                    )
                elif task_name == "URBAN_PRESENCE":
                    trace.append("Identified single-image urban presence VQA query.")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id="SINGLE_IMAGE_VQA",
                        target_observation="single",
                        spatial_sector=detected_sector,
                        requested_measurement="urban",
                        confidence=0.93,
                        reasoning_trace=trace
                    )
                elif task_name == "LAND_COVER_CLASSIFICATION":
                    trace.append("Identified land cover biome classification query.")
                    return AnalyticalRequest(
                        raw_query=query,
                        task_id="LAND_COVER_CLASSIFICATION",
                        target_observation="single",
                        spatial_sector=detected_sector,
                        confidence=0.95,
                        reasoning_trace=trace
                    )

        # ---------------------------------------------------------------------
        # 8. Check for Ambiguous Vague Queries Needing Clarification
        # ---------------------------------------------------------------------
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

        # ---------------------------------------------------------------------
        # 9. Check for Text-Guided Visual Grounding Queries
        # ---------------------------------------------------------------------
        if re.search(r'\b(where is|locate|box|find the|show me where|pinpoint|bounding box)\b', q_lower):
            trace.append("Identified text-guided visual grounding query.")
            return AnalyticalRequest(
                raw_query=query,
                task_id="VISUAL_GROUNDING",
                target_observation="single",
                spatial_sector=detected_sector,
                is_follow_up=has_prior_result,
                confidence=0.92,
                reasoning_trace=trace
            )

        # ---------------------------------------------------------------------
        # 10. Check for Direct Bitemporal Change Detection Queries
        # ---------------------------------------------------------------------
        if re.search(r'\b(what changed|changes occurred|what has changed|detect change|surface change|find differences|difference between (these|the two))\b', q_lower):
            trace.append("Identified bitemporal change detection query.")
            t1, t2 = session.get_pair()
            target_obs = "pair" if (t1 and t2) else "t1"
            return AnalyticalRequest(
                raw_query=query,
                task_id="CHANGE_DETECTION",
                target_observation=target_obs,
                spatial_sector=detected_sector,
                requested_measurement=measurement_type,
                confidence=0.95,
                reasoning_trace=trace
            )

        # ---------------------------------------------------------------------
        # 11. Route via v2.0 Intent Router (Fallback for Unstructured Queries)
        # ---------------------------------------------------------------------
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
            is_follow_up=has_prior_result,
            confidence=route.confidence,
            reasoning_trace=trace
        )
