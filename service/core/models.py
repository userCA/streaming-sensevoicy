"""
Data types and models for the realtime server
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, AsyncIterator, Iterator
from enum import Enum
import numpy as np
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# Configuration Models
class ServerConfig(BaseSettings):
    """Server configuration with environment variable support"""
    host: str = Field("0.0.0.0", description="Server host")
    port: int = Field(8082, description="Server port")
    model_path: str = Field("iic/SenseVoiceSmall", description="SenseVoice model path")
    device: str = Field("cpu", description="Device for model inference")
    use_mock: bool = Field(False, description="Whether to use mock processor")
    
    class Config:
        env_prefix = "SENSEVOICE_"


class AudioConfig(BaseModel):
    """Audio processing configuration"""
    sample_rate: int = 16000
    chunk_duration: float = 0.1
    enable_vad: bool = True
    vad_threshold: float = 0.5
    vad_min_silence_duration_ms: int = 550


# Event System
class EventType(str, Enum):
    """Event types for WebSocket communication"""
    CONFIGURE = "configure"
    START_STREAM = "start_stream"
    AUDIO_DATA = "audio_data"
    STOP_STREAM = "stop_stream"
    CLOSE_CONNECTION = "close_connection"
    
    # Server events
    CONFIGURED = "configured"
    STREAM_STARTED = "stream_started"
    STREAM_STOPPED = "stream_stopped"
    TRANSCRIPTION = "transcription"
    ERROR = "error"


class SessionState(Enum):
    """Session states"""
    CREATED = "created"
    CONFIGURED = "configured"
    STREAMING = "streaming"
    STOPPED = "stopped"
    CLOSED = "closed"


# Event Models
class BaseEvent(BaseModel):
    """Base event with common fields"""
    type: EventType
    session_id: Optional[str] = None
    timestamp: Optional[float] = None


class ConfigureEvent(BaseEvent):
    """Configuration event"""
    type: EventType = EventType.CONFIGURE
    config: AudioConfig


class TranscriptionResult(BaseModel):
    """Transcription result data"""
    timestamps: list[list[int]]  # List of [start, end] timestamp pairs
    text: str
    is_final: bool = False


class TranscriptionEvent(BaseEvent):
    """Transcription result event"""
    type: EventType = EventType.TRANSCRIPTION
    data: TranscriptionResult


class ErrorEvent(BaseEvent):
    """Error event"""
    type: EventType = EventType.ERROR
    error_code: str
    message: str


class StatusEvent(BaseEvent):
    """Status change event"""
    success: bool = True
    message: Optional[str] = None


# Abstract Interfaces
class AudioProcessor(ABC):
    """Abstract interface for audio processing"""
    
    @abstractmethod
    async def process(self, audio_data: np.ndarray, is_final: bool) -> AsyncIterator[Dict[str, Any]]:
        """Process audio data and yield results"""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset processor state"""
        pass


class VADProcessor(ABC):
    """Abstract interface for Voice Activity Detection"""
    
    @abstractmethod
    def process(self, audio_chunk: np.ndarray) -> Iterator[tuple]:
        """Process audio chunk and return VAD results"""
        pass


class EventHandler(ABC):
    """Abstract interface for event handling"""
    
    @abstractmethod
    async def handle(self, event_data: Dict[str, Any], session: 'Session') -> None:
        """Handle specific event type"""
        pass