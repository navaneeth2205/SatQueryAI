"""
SatQuery AI v2.0 - Conversational Intent Schema (Specialist 1).

Defines structured analytical requests generated from natural language dialogues.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class SpatialSector(str, Enum):
    ALL = "all"
    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"
    CENTER = "center"
    NORTH_EAST = "north_east"
    NORTH_WEST = "north_west"
    SOUTH_EAST = "south_east"
    SOUTH_WEST = "south_west"


@dataclass
class AnalyticalRequest:
    """Structured analytical specification interpreted from user query and context."""
    raw_query: str
    task_id: str                      # CHANGE_DETECTION, LAND_COVER_CLASSIFICATION, etc.
    target_observation: str           # "single", "t1", "t2", "pair", "previous_result"
    spatial_sector: SpatialSector = SpatialSector.ALL
    requested_measurement: Optional[str] = None  # "area", "percentage", "count", "classes"
    is_follow_up: bool = False
    requires_clarification: bool = False
    clarification_message: Optional[str] = None
    clarification_options: List[str] = field(default_factory=list)
    confidence: float = 1.0
    reasoning_trace: List[str] = field(default_factory=list)
