"""
SatQuery AI v2.0 - Conversational Satellite Intelligence Package Root.
"""

from satquery.conversation.engine import ConversationalEngine
from satquery.conversation.session_manager import SessionManager, ConversationSession, ConversationTurn
from satquery.conversation.upload_manager import UploadManager, UploadedObservation
from satquery.conversation.capabilities import CAPABILITY_REGISTRY, get_capability, list_capabilities
from satquery.conversation.schema import AnalyticalRequest, SpatialSector

__all__ = [
    "ConversationalEngine",
    "SessionManager",
    "ConversationSession",
    "ConversationTurn",
    "UploadManager",
    "UploadedObservation",
    "CAPABILITY_REGISTRY",
    "get_capability",
    "list_capabilities",
    "AnalyticalRequest",
    "SpatialSector",
]
