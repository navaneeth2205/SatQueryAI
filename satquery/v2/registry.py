"""
SatQuery AI v2.0 - Specialist Registry for Champion Models.

Manages active v2.0 specialist models, validates input contracts,
and provides transparent structured stubs for unsupported tasks.
"""

from pathlib import Path
from typing import Any, Dict, Optional
from satquery.taxonomy import TaskType, TASK_REGISTRY
from satquery.specialists.base import BaseSpecialist, SpecialistResult, SpecialistStatus
from satquery.v2.specialists.land_cover import LandCoverClassifierV2
from satquery.v2.specialists.change_detection import ChangeDetectionV2


class V2SpecialistRegistry:
    """
    Central registry for analytical specialist models in v2.0.
    Enforces explicit capability checking and transparent unavailability reporting.
    """

    def __init__(self, device: Optional[str] = None):
        self._specialists: Dict[TaskType, BaseSpecialist] = {}
        self._dispatch_cache: Dict[Any, SpecialistResult] = {}
        self.device = device

        # Register default v2.0 champions
        self.register(LandCoverClassifierV2())
        self.register(ChangeDetectionV2(device=device))

    def clear_cache(self) -> None:
        self._dispatch_cache.clear()

    def register(self, specialist: BaseSpecialist) -> None:
        for task in specialist.supported_tasks:
            self._specialists[task] = specialist
        self.clear_cache()

    def get_specialist(self, task: TaskType) -> Optional[BaseSpecialist]:
        return self._specialists.get(task)

    def dispatch(self, task: TaskType, input_data: Any = None) -> SpecialistResult:
        cache_key = (task.value, id(input_data))
        if cache_key in self._dispatch_cache:
            return self._dispatch_cache[cache_key]

        task_def = TASK_REGISTRY.get(task)
        display_name = task_def.display_name if task_def else task.value
        req_input_desc = (
            f"Requires {task_def.required_input.value.replace('_', ' ')} observation"
            if task_def else "Input requirements unspecified"
        )

        specialist = self.get_specialist(task)

        # 1. Handle Unsupported Tasks (Explicit Stubs)
        if specialist is None:
            planned_target = task_def.specialist_model_family if task_def else "specialist_model"
            res = SpecialistResult(
                status=SpecialistStatus.UNAVAILABLE,
                task=task.value,
                unavailable_reason=(
                    f"No active specialist model is currently registered for '{display_name}'. "
                    f"Planned specialist '{planned_target}' is scheduled for future milestones."
                ),
                required_inputs_description=req_input_desc,
                execution_metadata={
                    "registered_specialist": None,
                    "target_model_family": planned_target,
                    "is_stub": True
                }
            )
            self._dispatch_cache[cache_key] = res
            return res

        # 2. Check Input Compatibility
        is_compat, error_msg = specialist.supports_input(input_data)
        if not is_compat:
            res = SpecialistResult(
                status=SpecialistStatus.INCOMPATIBLE_INPUT,
                task=task.value,
                unavailable_reason=f"Incompatible input: {error_msg}",
                required_inputs_description=req_input_desc,
                execution_metadata={
                    "specialist_name": specialist.name,
                    "is_stub": False
                }
            )
            self._dispatch_cache[cache_key] = res
            return res

        # 3. Execute Validated Specialist
        res = specialist.predict(input_data)
        self._dispatch_cache[cache_key] = res
        return res
