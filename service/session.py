"""
Session management for WebSocket connections
"""

import uuid
import time
from typing import Optional, Dict
from websockets.server import WebSocketServerProtocol
import logging

logger = logging.getLogger(__name__)

from .core.models import (
    SessionState, AudioConfig, BaseEvent, ErrorEvent, StatusEvent, EventType
)
from .workflow.audio_workflow import AudioProcessingWorkflow
from .core.base import ServiceContainer


class Session:
    """Session management for WebSocket connections - Single Responsibility: Connection & State Management"""
    
    def __init__(self, session_id: str, websocket: WebSocketServerProtocol, service_container: ServiceContainer):
        self.session_id = session_id
        self.websocket = websocket
        self.service_container = service_container
        self.state = SessionState.CREATED
        self.config: Optional[AudioConfig] = None
        self.audio_data_processor: Optional[AudioProcessingWorkflow] = None
    
    @property
    def is_configured(self) -> bool:
        """Check if session is configured"""
        return self.state in [SessionState.CONFIGURED, SessionState.STREAMING]
    
    @property
    def is_streaming(self) -> bool:
        """Check if session is streaming"""
        return self.state == SessionState.STREAMING
    
    async def send_event(self, event: BaseEvent):
        """Send event to client"""
        event.session_id = self.session_id
        event.timestamp = time.time()
        await self.websocket.send(event.model_dump_json())
    
    def configure(self, config: AudioConfig):
        """Configure session with audio data processor (Dependency Injection)"""
        self.config = config
        self.audio_data_processor = AudioProcessingWorkflow(config, self.service_container)
        self.state = SessionState.CONFIGURED
        logger.info(f"Session {self.session_id} configured")
    
    async def start_stream(self):
        """Start audio streaming"""
        if not self.is_configured:
            raise ValueError("Session not configured")
        
        self.state = SessionState.STREAMING
        
        # Reset audio data processor if available
        if self.audio_data_processor:
            self.audio_data_processor.reset()
        
        status_event = StatusEvent(
            type=EventType.STREAM_STARTED,
            success=True,
            message='Stream started'
        )
        await self.send_event(status_event)
        logger.info(f"Stream started for session {self.session_id}")
    
    async def stop_stream(self):
        """Stop audio streaming"""
        if self.state != SessionState.STREAMING:
            logger.warning(f"Attempting to stop non-streaming session {self.session_id}")
            return
        
        # Finalize audio processing to flush remaining buffer
        if hasattr(self, 'audio_data_processor') and self.audio_data_processor:
            await self.audio_data_processor.finalize(self)

        self.state = SessionState.STOPPED
        status_event = StatusEvent(
            type=EventType.STREAM_STOPPED,
            success=True,
            message='Stream stopped'
        )
        await self.send_event(status_event)
        logger.info(f"Stream stopped for session {self.session_id}")
    
    async def close(self):
        """Close session and cleanup resources"""
        self.state = SessionState.CLOSED
        logger.info(f"Session {self.session_id} closed")


class SessionManager:
    """Manage WebSocket sessions"""
    
    def __init__(self, service_container: ServiceContainer):
        self.sessions: Dict[str, Session] = {}
        self.service_container = service_container
    
    def create_session(self, websocket: WebSocketServerProtocol) -> Session:
        """Create new session"""
        session_id = str(uuid.uuid4())
        session = Session(session_id, websocket, self.service_container)
        self.sessions[session_id] = session
        logger.info(f"Session {session_id} created")
        return session
    
    async def close_session(self, session_id: str):
        """Close and cleanup session"""
        if session_id in self.sessions:
            await self.sessions[session_id].close()
            del self.sessions[session_id]
            logger.info(f"Session {session_id} removed")