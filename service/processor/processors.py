"""Audio and VAD processors - Domain-specific implementations"""

from abc import ABC, abstractmethod
from math import log
from typing import Dict, Any, AsyncIterator, Iterator
import numpy as np
from pysilero import VADIterator
import logging
import time
import sys

logger = logging.getLogger(__name__)

from ..core.models import AudioProcessor, VADProcessor

from sensevoice.streaming_sensevoice import StreamingSenseVoice
STREAMING_SENSEVOICE_AVAILABLE = True


StreamingSenseVoice.load_model(model="iic/SenseVoiceSmall", device="cpu")


class SenseVoiceProcessor(AudioProcessor):
    """SenseVoice implementation of AudioProcessor (Single Responsibility)"""
    
    def __init__(self, model_path: str, device: str):
        self.model = StreamingSenseVoice(model=model_path, device=device)
    
    async def process(self, audio_data: np.ndarray, is_final: bool) -> AsyncIterator[Dict[str, Any]]:
        """Process audio with SenseVoice model"""
        start = time.time()
        flag = False
        for result in self.model.streaming_inference(audio_data, is_final):
            if flag is False: 
                end = time.time()
                flag = True
                logger.info(f"处理时间: {end - start} 秒")
            yield result
        
    
    def reset(self) -> None:
        """Reset model state"""
        self.model.reset()


class MockProcessor(AudioProcessor):
    """Mock processor for development and testing"""
    
    def __init__(self):
        logger.info(f"Initializing MockProcessor")

    async def process(self, audio_data: np.ndarray, is_final: bool) -> AsyncIterator[Dict[str, Any]]:
        # Return mock result in the same format as SenseVoice
        yield {"text": "Mock recognition result"}

    def reset(self) -> None:
        logger.info("MockProcessor reset method invoked.")


class SileroVADProcessor(VADProcessor):
    """Silero VAD implementation (Single Responsibility)"""
    
    def __init__(self, threshold: float = 0.5, min_silence_duration_ms: int = 550):
        logger.info("初始化vad")
        self.vad_iterator = VADIterator(
            version="v5",
            threshold=threshold,
            min_silence_duration_ms=min_silence_duration_ms
        )
    
    def process(self, audio_chunk: np.ndarray) -> Iterator[tuple]:
        """Process audio chunk with VAD"""
        return self.vad_iterator(audio_chunk)


