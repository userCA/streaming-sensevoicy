"""
Dedicated audio data processor
"""

import logging
import io
from typing import TYPE_CHECKING
import numpy as np
import soundfile as sf

from ..core.base import ServiceContainer
from ..core.models import (
    AudioConfig, ErrorEvent, TranscriptionEvent, TranscriptionResult
)

if TYPE_CHECKING:
    from ..session import Session

logger = logging.getLogger(__name__)

class AudioProcessingWorkflow:
    """Dedicated audio data processor - Single Responsibility for audio processing"""
    
    def __init__(self, audio_config: AudioConfig, service_container: ServiceContainer):
        self.config = audio_config
        self.service_container = service_container
        # Get processors from service container (configuration handled internally)
        self.audio_processor = self.service_container.get_audio_processor()
        self.vad_processor = self.service_container.get_vad_processor(self.config)
        self.audio_buffer = np.array([], dtype=np.float32)
        self.chunk_size = int(audio_config.chunk_duration * audio_config.sample_rate)
    
    async def process(self, audio_chunk: np.ndarray, session: 'Session'):
        """Process incoming audio chunk"""
        try:
            # Convert int16 to float32 if necessary
            if audio_chunk.dtype == np.int16:
                samples = audio_chunk.astype(np.float32) / 32768.0
            else:
                samples = audio_chunk
            
            # Add to buffer and process
            self.audio_buffer = np.concatenate((self.audio_buffer, samples))
            await self._process_audio_chunks(session)
            
        except Exception as e:
            logger.error(f"Audio processing error: {e}")
            await session.send_event(ErrorEvent(
                error_code="AUDIO_PROCESSING_ERROR",
                message=str(e)
            ))
    
    async def _process_audio_chunks(self, session: 'Session'):
        """Process audio chunks"""
        while len(self.audio_buffer) >= self.chunk_size:
            chunk = self.audio_buffer[:self.chunk_size]
            self.audio_buffer = self.audio_buffer[self.chunk_size:]
            
            if self.config.enable_vad and self.vad_processor:
                await self._process_with_vad(chunk, session)
            else:
                await self._process_without_vad(chunk, session)
    
    async def _process_with_vad(self, chunk: np.ndarray, session: 'Session'):
        """Process audio chunk with VAD"""
        if self.vad_processor is None:
            raise ValueError("VAD processor not initialized")
        
        for speech_dict, speech_samples in self.vad_processor.process(chunk):
            if "start" in speech_dict:
                self.audio_processor.reset()
            
            is_final = "end" in speech_dict
            
            # Process with audio processor
            async for result in self.audio_processor.process(speech_samples, is_final):
                if result.get("text"):
                    await session.send_event(TranscriptionEvent(
                        data=TranscriptionResult(
                            timestamps=result["timestamps"],
                            text=result["text"],
                            is_final=is_final
                        ) 
                    ))
    
    async def _process_without_vad(self, chunk: np.ndarray, session: 'Session'):
        """Process audio chunk without VAD"""
        async for result in self.audio_processor.process(chunk, False):
            if result["text"]:
                await session.send_event(TranscriptionEvent(
                    data=TranscriptionResult(
                        timestamps=result["timestamps"],
                        text=result["text"],
                        is_final=False
                    )
                ))
    
    def reset(self):
        """Reset audio processor state"""
        self.audio_buffer = np.array([], dtype=np.float32)
        if self.audio_processor:
            self.audio_processor.reset()