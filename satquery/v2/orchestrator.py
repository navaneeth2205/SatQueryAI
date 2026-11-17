"""
SatQuery AI v2.0 - End-to-End Pipeline Orchestration Engine.

Coordinates:
- v2.0 TaskRouterV2 (Platt-Calibrated LinearSVC with FeatureUnion)
- v2.0 SpecialistRegistry (Class-Weighted LightGBM & 3-Way TTA Siamese ResNet-18)
- Configurable routing policies ('provisional' vs 'clarify')
- Complete 5-step observable execution trace and evidence reporting
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from satquery.taxonomy import TaskType, TASK_REGISTRY
from satquery.orchestrator import SatQueryResponse
from satquery.evidence import format_evidence, EvidenceReport
from satquery.utils.metadata import extract_observation_metadata
from satquery.v2.specialists.router import TaskRouterV2
from satquery.v2.registry import V2SpecialistRegistry
from satquery.specialists.base import SpecialistResult, SpecialistStatus


class SatQueryEngineV2:
    """
    v2.0 Orchestrator utilizing champion models.
    Coordinates TaskRouterV2 and V2SpecialistRegistry.
    """

    def __init__(
        self,
        router: Optional[TaskRouterV2] = None,
        registry: Optional[V2SpecialistRegistry] = None,
        routing_policy: str = "provisional",
        device: Optional[str] = None
    ):
        self.router = router if router else TaskRouterV2.load()
        self.registry = registry if registry else V2SpecialistRegistry(device=device)
        if routing_policy not in ("provisional", "clarify"):
            raise ValueError(f"Unknown routing policy '{routing_policy}'.")
        self.routing_policy = routing_policy

    def process_query(
        self,
        query: str,
        input_data: Any = None
    ) -> SatQueryResponse:
        trace: List[str] = [
            f"[Trace 1/5] Ingested query: \"{query}\" via v2.0 Orchestrator.",
        ]

        obs_meta = extract_observation_metadata(input_data)
        route = self.router.predict(query, image_metadata=obs_meta)
        task_str = route.task

        trace.append(
            f"[Trace 2/5] v2.0 Task Router (LinearSVC) classified intent as '{task_str}' "
            f"with {route.confidence*100:.1f}% confidence."
        )

        if route.requires_review:
            if self.routing_policy == "clarify":
                execution_policy = "CLARIFICATION_REQUIRED"
                clarification_answer = (
                    f"Your query '{query}' was classified as '{task_str}' with {route.confidence*100:.1f}% confidence, "
                    f"which falls below the safety review threshold ({self.router.confidence_threshold*100:.1f}%). "
                    f"Please clarify your request."
                )
                trace.append(f"[Policy Guard] Triggered CLARIFICATION_REQUIRED safety policy.")
                empty_report = EvidenceReport(
                    task=task_str,
                    answer=clarification_answer,
                    status="NEEDS_CLARIFICATION",
                    detected_classes=[],
                    class_probabilities={},
                    thresholds_applied={},
                    evidence_points=[
                        f"[Status] NEEDS_CLARIFICATION",
                        f"[Confidence] {route.confidence*100:.1f}% (threshold: {self.router.confidence_threshold*100:.1f}%)",
                        f"[Tentative Task] {task_str}"
                    ],
                    sensor_feature_summary={"route": route.to_dict()}
                )
                return SatQueryResponse(
                    query=query,
                    status="NEEDS_CLARIFICATION",
                    execution_policy=execution_policy,
                    routed_task=task_str,
                    routed_task_display=task_str.replace("_", " ").title(),
                    router_confidence=route.confidence,
                    requires_human_review=True,
                    answer=clarification_answer,
                    evidence=empty_report,
                    execution_trace=trace,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    text_task=route.text_task,
                    text_confidence=route.text_confidence,
                    selected_task=route.selected_task,
                    input_compatibility=route.input_compatibility,
                    routing_reason=route.routing_reason,
                    attached_modality=(obs_meta.modality.value if hasattr(obs_meta.modality, "value") else str(obs_meta.modality)) if (obs_meta and obs_meta.modality) else None
                )
            else:
                execution_policy = "PROVISIONAL_EXECUTION"
                trace.append(f"[Safety Trace] Routing confidence {route.confidence*100:.1f}% below threshold. Executing provisionally.")
        else:
            execution_policy = "STANDARD_EXECUTION"

        try:
            task_enum = TaskType(task_str)
        except ValueError:
            task_enum = None

        if task_enum is None:
            specialist_result = SpecialistResult(
                status=SpecialistStatus.UNAVAILABLE,
                task=task_str,
                unavailable_reason=f"Task '{task_str}' is not recognized in active taxonomy."
            )
        else:
            trace.append(f"[Trace 3/5] Dispatching to v2.0 Specialist Registry for task '{task_str}'...")
            specialist_result = self.registry.dispatch(task_enum, input_data)

        if specialist_result.status == SpecialistStatus.UNAVAILABLE:
            status = "UNAVAILABLE_SPECIALIST"
            trace.append(f"[Trace 4/5] Task Unavailable: {specialist_result.unavailable_reason}")
            evidence = format_evidence(specialist_result)
        elif specialist_result.status == SpecialistStatus.INCOMPATIBLE_INPUT:
            status = "INCOMPATIBLE_INPUT"
            trace.append(f"[Trace 4/5] Input Error: {specialist_result.unavailable_reason}")
            evidence = format_evidence(specialist_result)
        else:
            status = "PROVISIONAL_SUCCESS" if execution_policy == "PROVISIONAL_EXECUTION" else "SUCCESS"
            spec_name = specialist_result.execution_metadata.get("specialist_name", "v2Specialist")
            summary_txt = specialist_result.execution_metadata.get("summary", ", ".join(specialist_result.predictions[:2]))
            trace.append(f"[Trace 4/5] Executed {spec_name}: {summary_txt}")
            evidence = format_evidence(specialist_result)

        trace.append(f"[Trace 5/5] Synthesized explainable evidence report (status: {status}).")

        return SatQueryResponse(
            query=query,
            status=status,
            execution_policy=execution_policy,
            routed_task=task_str,
            routed_task_display=task_str.replace("_", " ").title(),
            router_confidence=route.confidence,
            requires_human_review=route.requires_review,
            answer=evidence.answer,
            evidence=evidence,
            execution_trace=trace,
            timestamp=datetime.now(timezone.utc).isoformat(),
            text_task=route.text_task,
            text_confidence=route.text_confidence,
            selected_task=route.selected_task,
            input_compatibility=route.input_compatibility,
            routing_reason=route.routing_reason,
            attached_modality=(obs_meta.modality.value if hasattr(obs_meta.modality, "value") else str(obs_meta.modality)) if (obs_meta and obs_meta.modality) else None
        )
