import logging
from abc import ABC, abstractmethod

from sensevoice.streaming_sensevoice import StreamingSenseVoice

logger = logging.getLogger(__name__)
from ..core.models import AudioProcessor, VADProcessor
from .processors import MockProcessor, SenseVoiceProcessor, SileroVADProcessor

class AbstractProcessorFactory(ABC):
    """Abstract base class for processor factories"""

    @abstractmethod
    def create_audio_processor(self) -> AudioProcessor:
        """Create an audio processor"""
        pass

    @abstractmethod
    def create_vad_processor(self, threshold: float = 0.5, min_silence_duration_ms: int = 550) -> VADProcessor:
        """Create a VAD processor"""
        pass


class MockProcessorFactory(AbstractProcessorFactory):

    def create_audio_processor(self) -> AudioProcessor:
        """Create a mock audio processor"""
        logger.info("Creating MockProcessor")
        return MockProcessor()

    def create_vad_processor(self, threshold: float = 0.5, min_silence_duration_ms: int = 550) -> VADProcessor:
        """Create a mock VAD processor"""
        return SileroVADProcessor(threshold, min_silence_duration_ms)


class SenseVoiceProcessorFactory(AbstractProcessorFactory):
    """Factory for creating SenseVoice processors"""
    def __init__(self):
        # Get config from global service container
        from ..core.base import get_service_container
        config = get_service_container().config
        self.model_path = config.model_path

        self.streaming_sensevoice = StreamingSenseVoice
        self.device = config.device

    def create_audio_processor(self) -> AudioProcessor:
        """Create a SenseVoice audio processor"""
        logger.info(f"Creating SenseVoiceProcessor: {self.model_path}")
        return SenseVoiceProcessor(self.model_path, self.device)

    def create_vad_processor(self, threshold: float = 0.5, min_silence_duration_ms: int = 550) -> VADProcessor:
        """Create a Silero VAD processor"""
        return SileroVADProcessor(threshold, min_silence_duration_ms)


class ProcessorFactory:
    def __init__(self):
        # Get config from global service container
        from ..core.base import get_service_container
        config = get_service_container().config
        
        self.factory: AbstractProcessorFactory
        if config.use_mock:
            self.factory = MockProcessorFactory()
        else:
            self.factory = SenseVoiceProcessorFactory()

    def create_audio_processor(self) -> AudioProcessor:
        """Create audio processor using the configured factory"""
        return self.factory.create_audio_processor()
    
    def create_vad_processor(self, threshold: float = 0.5, min_silence_duration_ms: int = 550) -> VADProcessor:
        """Create VAD processor using the configured factory"""
        return self.factory.create_vad_processor(threshold, min_silence_duration_ms)