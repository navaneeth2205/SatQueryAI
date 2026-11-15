"""
SatQuery AI v2.0 - Unified Conversational Satellite Intelligence Engine.

Coordinates:
- SessionManager (conversation memory & observation bindings)
- UploadManager (secure file ingestion & raster validation)
- IntentParser (natural language question interpretation & ambiguity handling)
- ToolOrchestrator (specialist model execution: ChangeDetectionV2 & LandCoverV2)
- VisualSemanticGroundingEngine (qualitative visual understanding)
- AnswerGenerator (grounded, dynamic natural language answers & visual payloads)
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from satquery.conversation.schema import AnalyticalRequest
from satquery.conversation.session_manager import SessionManager, ConversationSession, ConversationTurn
from satquery.conversation.upload_manager import UploadManager, UploadedObservation
from satquery.conversation.intent_parser import IntentParser
from satquery.conversation.tool_orchestrator import ToolOrchestrator
from satquery.conversation.vlm_engine import VisualSemanticGroundingEngine
from satquery.conversation.answer_generator import AnswerGenerator


class ConversationalEngine:
    """
    Main orchestrator for conversational satellite-image intelligence in SatQuery AI v2.0.
    """

    def __init__(
        self,
        session_manager: Optional[SessionManager] = None,
        upload_manager: Optional[UploadManager] = None,
        intent_parser: Optional[IntentParser] = None,
        tool_orchestrator: Optional[ToolOrchestrator] = None,
        vlm_engine: Optional[VisualSemanticGroundingEngine] = None,
        answer_generator: Optional[AnswerGenerator] = None
    ):
        self.sessions = session_manager if session_manager else SessionManager()
        self.uploads = upload_manager if upload_manager else UploadManager()
        self.parser = intent_parser if intent_parser else IntentParser()
        self.tools = tool_orchestrator if tool_orchestrator else ToolOrchestrator()
        self.vlm = vlm_engine if vlm_engine else VisualSemanticGroundingEngine()
        self.generator = answer_generator if answer_generator else AnswerGenerator()

    def handle_upload(
        self,
        session_id: str,
        file_bytes: bytes,
        filename: str,
        role: str = "single",
        gsd_hint: Optional[float] = None
    ) -> Dict[str, Any]:
        """Process and bind an uploaded satellite observation to the user's session."""
        session = self.sessions.get_or_create(session_id)
        obs = self.uploads.process_file_bytes(
            file_bytes=file_bytes,
            filename=filename,
            session_id=session_id,
            role=role,
            gsd_hint=gsd_hint
        )
        session.bind_image(obs, role=role)
        session.persist()
        return obs.to_dict()

    def process_message(
        self,
        session_id: str,
        query: str
    ) -> ConversationTurn:
        """
        End-to-end processing of a user natural-language message.
        """
        session = self.sessions.get_or_create(session_id)
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"

        # 1. Parse and interpret user question in context
        request: AnalyticalRequest = self.parser.parse(query, session)

        # 2. Check if clarification is required
        if request.requires_clarification:
            turn = ConversationTurn(
                turn_id=turn_id,
                user_query=query,
                interpreted_task="CLARIFICATION_REQUIRED",
                assistant_response=request.clarification_message or "Could you clarify what analysis you would like performed?",
                timestamp=datetime.now(timezone.utc).isoformat(),
                clarification_options=request.clarification_options
            )
            session.add_turn(turn)
            session.persist()
            return turn

        # 3. Check for qualitative visual semantic questions if image is uploaded
        visual_semantics = None
        obs = session.get_image("single") or session.get_image("t1") or session.get_image("t2")
        if obs:
            visual_semantics = self.vlm.analyze_visual_semantics(obs)

        # 4. Dispatch to verified analytical tools
        tool_results = self.tools.execute(request, session)

        # 5. Generate dynamically grounded natural language answer & evidence payload
        answer_text, visual_payload, advanced_details = self.generator.generate_response(
            request=request,
            tool_results=tool_results,
            session=session,
            visual_semantics=visual_semantics
        )

        # 6. Formulate conversation turn
        turn = ConversationTurn(
            turn_id=turn_id,
            user_query=query,
            interpreted_task=request.task_id,
            assistant_response=answer_text,
            timestamp=datetime.now(timezone.utc).isoformat(),
            visual_evidence_type=visual_payload.get("type") if visual_payload else None,
            visual_evidence_payload=visual_payload,
            structured_prediction=tool_results,
            advanced_details=advanced_details
        )

        session.add_turn(turn)
        session.persist()
        return turn
