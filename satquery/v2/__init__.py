"""
SatQuery AI v2.0 Package Root.

Exposes v2.0 specialist registry, orchestrator engine, and models.
"""

from satquery.v2.orchestrator import SatQueryEngineV2
from satquery.v2.registry import V2SpecialistRegistry
from satquery.v2.specialists.router import TaskRouterV2
from satquery.v2.specialists.land_cover import LandCoverClassifierV2
from satquery.v2.specialists.change_detection import ChangeDetectionV2

__all__ = [
    "SatQueryEngineV2",
    "V2SpecialistRegistry",
    "TaskRouterV2",
    "LandCoverClassifierV2",
    "ChangeDetectionV2",
]
