"""
Real-time speech recognition service package
"""

from .server import run_server
from .core.models import ServerConfig, AudioConfig
from .session import Session, SessionManager
from .handlers.factory import EventHandlerFactory
from .core.base import ServiceContainer
from .processor.factory import ProcessorFactory

__all__ = [
    'run_server', 
    'ServerConfig',
    'AudioConfig',
    'Session',
    'SessionManager',
    'EventHandlerFactory',
    'ServiceContainer',  # New dependency injection container
    'SenseVoiceProcessor',
    'SileroVADProcessor',
    'ProcessorFactory'
]