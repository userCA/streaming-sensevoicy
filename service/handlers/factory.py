"""
Event handlers for WebSocket communication
"""

from typing import Optional
import logging

logger = logging.getLogger(__name__)

from ..core.models import (
    EventHandler, EventType, ErrorEvent
)
from .event_handlers import (
    SessionConfigurationHandler, StreamControlHandler, AudioProcessingHandler
)


class EventHandlerFactory:
    """Improved factory following Open/Closed Principle"""
    
    def __init__(self, container=None):
        self.container = container
        self._handlers = {}
        self._register_default_handlers()
    
    def _register_default_handlers(self):
        """Register default event handlers"""
        self._handlers[EventType.CONFIGURE] = SessionConfigurationHandler(self.container)
        self._handlers[EventType.START_STREAM] = StreamControlHandler('start')
        self._handlers[EventType.STOP_STREAM] = StreamControlHandler('stop')
        self._handlers[EventType.AUDIO_DATA] = AudioProcessingHandler()
    
    def register_handler(self, event_type: 'EventType', handler: EventHandler):
        """Register custom event handler (Open/Closed Principle)"""
        self._handlers[event_type] = handler
        logger.info(f"Registered custom handler for {event_type}")
    
    def get_handler(self, event_type: 'EventType') -> EventHandler:
        """Get handler for event type"""
        if event_type not in self._handlers:
            raise ValueError(f"No handler registered for event type: {event_type}")
        return self._handlers[event_type]
    
    def get_audio_data_handler(self) -> EventHandler:
        """Get audio data handler"""
        return AudioProcessingHandler(self.container)