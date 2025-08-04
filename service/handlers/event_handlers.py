"""Specialized event handlers following Single Responsibility Principle"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import logging
import numpy as np
import base64
import binascii
import io
import soundfile as sf

from ..core.models import (
    EventHandler, AudioConfig, StatusEvent, ErrorEvent,
    EventType
)


logger = logging.getLogger(__name__)


class SessionConfigurationHandler(EventHandler):
    """Handles only session configuration logic"""
    
    def __init__(self, container=None):
        self.container = container
    
    async def handle(self, event_data: Dict[str, Any], session: 'Session') -> None:
        """Configure session with audio settings"""
        try:
            audio_config = AudioConfig(**event_data.get('config', {}))
            
            # Get audio processor using dependency injection
            use_mock = event_data.get('use_mock', None)

            container_to_use = self.container

            session.configure(audio_config)
            
            status_event = StatusEvent(
                type=EventType.CONFIGURED,
                success=True,
                message='Session configured successfully'
            )
            await session.send_event(status_event)
            
        except Exception as e:
            logger.error(f"Configuration failed: {e}")
            error_event = ErrorEvent(
                type=EventType.ERROR,
                error_code='configuration_failed',
                message=str(e)
            )
            await session.send_event(error_event)
    



class StreamControlHandler(EventHandler):
    """Handles stream start/stop operations"""
    
    def __init__(self, action: str):
        self.action = action
    
    async def handle(self, event_data: Dict[str, Any], session: 'Session') -> None:
        """Handle stream control operations"""
        try: 
            if self.action == 'start':
                await self._start_stream(session)
            elif self.action == 'stop':
                await self._stop_stream(session)
            else:
                raise ValueError(f"Unknown action: {self.action}")
                
        except Exception as e:
            logger.error(f"Stream control failed: {e}")
            error_event = ErrorEvent(
                type=EventType.ERROR,
                error_code='stream_control_failed',
                message=str(e)
            )
            await session.send_event(error_event)
    
    async def _start_stream(self, session: 'Session'):
        """Start audio streaming"""
        await session.start_stream()
    
    async def _stop_stream(self, session: 'Session'):
        """Stop audio streaming"""
        await session.stop_stream()


class AudioProcessingHandler(EventHandler):
    """Handles audio data processing"""
    async def handle(self, event: dict, session: 'Session'):
        audio_data = event.get("data")
        if not audio_data:
            return

        if not session.is_configured:
            await session.send_event(ErrorEvent(
                error_code="SESSION_NOT_CONFIGURED",
                message="Session not configured. Send a 'config' event first."
            ))
            return

        try:
            # The audio data is expected to be a base64 encoded string
            decoded_data = base64.b64decode(audio_data)
            
            # Convert binary data to numpy array
            buffer = io.BytesIO(decoded_data)
            samples, sr = sf.read(buffer, dtype="int16")
            buffer.close()
            
            # Process the audio chunk
            await session.audio_data_processor.process(samples, session)

        except binascii.Error as e:
            logger.error(f"Base64 decoding error: {e}")
            await session.send_event(ErrorEvent(
                error_code="INVALID_AUDIO_DATA",
                message="Invalid base64 for audio data."
            ))
        except Exception as e:
            logger.error(f"Audio processing error: {e}")
            await session.send_event(ErrorEvent(
                error_code="AUDIO_PROCESSING_FAILED",
                message=str(e)
            ))