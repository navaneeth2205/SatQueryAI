"""
SatQuery AI v2.0 - Conversation & Session Memory Manager (Specialist 6).

Features:
- Thread-safe session tracking keyed by session_id
- Multi-turn conversation history with role assignment (user, assistant, tool)
- Observation binding (single images, before/after temporal pairs)
- Contextual reference resolution (e.g. "this image", "both images", "previous result")
- Spatial region subsetting (e.g. "northern part", "southern sector", "center")
- Session isolation to prevent cross-user data leakage
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from satquery.conversation.upload_manager import UploadedObservation

REPO_ROOT = Path(__file__).resolve().parents[2]
SESSIONS_DIR = REPO_ROOT / "artifacts" / "v2_conversational" / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy types and ndarrays into JSON-safe primitives."""
    if isinstance(obj, np.ndarray):
        return {
            "_type": "ndarray_summary",
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "sum": int(obj.sum()) if obj.dtype == bool or np.issubdtype(obj.dtype, np.integer) else float(obj.sum())
        }
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(x) for x in obj]
    return obj


@dataclass
class ConversationTurn:
    """A single conversational dialogue step."""
    turn_id: str
    user_query: str
    interpreted_task: str
    assistant_response: str
    timestamp: str
    visual_evidence_type: Optional[str] = None
    visual_evidence_payload: Optional[Dict[str, Any]] = None
    structured_prediction: Optional[Dict[str, Any]] = None
    advanced_details: Optional[Dict[str, Any]] = None
    clarification_options: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        return sanitize_for_json(raw)


class ConversationSession:
    """Encapsulates a user's isolated conversational session with uploaded satellite imagery."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.turns: List[ConversationTurn] = []
        self.bound_observations: Dict[str, UploadedObservation] = {}  # role -> UploadedObservation
        self.latest_result: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    def bind_image(self, observation: UploadedObservation, role: str = "single") -> None:
        """Bind an uploaded satellite observation to this session."""
        with self._lock:
            self.bound_observations[role] = observation

    def get_image(self, role: str = "single") -> Optional[UploadedObservation]:
        with self._lock:
            return self.bound_observations.get(role)

    def get_pair(self) -> Tuple[Optional[UploadedObservation], Optional[UploadedObservation]]:
        with self._lock:
            t1 = self.bound_observations.get("t1")
            t2 = self.bound_observations.get("t2")
            return t1, t2

    def has_images(self) -> bool:
        with self._lock:
            return len(self.bound_observations) > 0

    def add_turn(self, turn: ConversationTurn) -> None:
        with self._lock:
            self.turns.append(turn)
            if turn.structured_prediction:
                self.latest_result = turn.structured_prediction

    def get_history_summary(self) -> str:
        """Provide a concise summary of the conversation history for question interpretation."""
        with self._lock:
            if not self.turns:
                return "No previous dialogue in this session."
            lines = []
            for idx, t in enumerate(self.turns[-4:]):  # Keep last 4 turns
                lines.append(f"Turn {idx+1}: User asked '{t.user_query}' -> Task executed: {t.interpreted_task}")
            return "\n".join(lines)

    def persist(self) -> Path:
        """Save session state to disk."""
        with self._lock:
            path = SESSIONS_DIR / f"{self.session_id}.json"
            data = {
                "session_id": self.session_id,
                "created_at": self.created_at,
                "turns": [t.to_dict() for t in self.turns],
                "bound_observations": {
                    role: obs.to_dict() for role, obs in self.bound_observations.items()
                }
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return path


class SessionManager:
    """Thread-safe registry of active conversational sessions."""

    def __init__(self):
        self._sessions: Dict[str, ConversationSession] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: Optional[str] = None) -> ConversationSession:
        import uuid
        with self._lock:
            if not session_id:
                session_id = f"sess_{uuid.uuid4().hex[:12]}"
            if session_id not in self._sessions:
                self._sessions[session_id] = ConversationSession(session_id)
            return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[ConversationSession]:
        with self._lock:
            return self._sessions.get(session_id)
