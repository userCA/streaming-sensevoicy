"""
Dedicated audio data processor
"""

import logging
from typing import TYPE_CHECKING
import numpy as np

from ..core.base import ServiceContainer
from ..core.models import (
    AudioConfig, ErrorEvent, TranscriptionEvent, TranscriptionResult
)

if TYPE_CHECKING:
    from ..session import Session

logger = logging.getLogger(__name__)

class AudioProcessingWorkflow:
    """Dedicated audio data processor"""
    
    def __init__(self, audio_config: AudioConfig, service_container: ServiceContainer):
        self.config = audio_config
        self.service_container = service_container
        # Get audio processor from service container
        self.audio_processor = self.service_container.get_audio_processor()
        self.audio_buffer = np.array([], dtype=np.float32)
        self.chunk_size = int(audio_config.chunk_duration * audio_config.sample_rate)
        
        logger.info("AudioProcessingWorkflow initialized for direct audio processing")
        self.session = None
    
    async def process(self, audio_chunk: bytes, session: 'Session'):
        """Process incoming audio chunk directly"""
        try:
            self.session = session
            
            # Convert bytes to numpy array
            audio_chunk = np.frombuffer(audio_chunk, dtype=np.int16)
            # Convert int16 to float32 if necessary
            if audio_chunk.dtype == np.int16:
                samples = audio_chunk.astype(np.float32) / 32768.0
            else:
                samples = audio_chunk
            
            # Add to buffer and process
            self.audio_buffer = np.concatenate((self.audio_buffer, samples))
            await self._process_audio_chunks(session, False)
            
        except Exception as e:
            logger.error(f"Audio processing error: {e}")
            await session.send_event(ErrorEvent(
                error_code="AUDIO_PROCESSING_ERROR",
                message=str(e)
            ))
    
    async def _process_audio_chunks(self, session: 'Session', is_final: bool = False):
        """Process audio chunks directly with the model"""
        while len(self.audio_buffer) >= self.chunk_size:
            chunk = self.audio_buffer[:self.chunk_size]
            self.audio_buffer = self.audio_buffer[self.chunk_size:]
            
            # Direct model processing
            async for result in self.audio_processor.process(chunk, False):
                if result["text"]:
                    await session.send_event(TranscriptionEvent(
                        data=TranscriptionResult(
                            text=result["text"],
                            is_final=False
                        )
                    ))
        
        # Process remaining buffer when finalizing
        if is_final and len(self.audio_buffer) > 0:
            # Send remaining audio with is_final=True to flush model buffer
            async for result in self.audio_processor.process(self.audio_buffer, True):
                if result["text"]:
                    await session.send_event(TranscriptionEvent(
                        data=TranscriptionResult(
                            text=result["text"],
                            is_final=True
                        )
                    ))
            self.audio_buffer = np.array([], dtype=np.float32)
    
    async def finalize(self, session: 'Session'):
        """Finalize processing and flush remaining audio buffer"""
        if len(self.audio_buffer) > 0:
            await self._process_audio_chunks(session, is_final=True)
    
    def reset(self):
        """Reset audio processor state"""
        self.audio_buffer = np.array([], dtype=np.float32)
        if self.audio_processor:
            self.audio_processor.reset()