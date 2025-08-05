"""Base service container and dependency injection"""

import logging

logger = logging.getLogger(__name__)

from .models import AudioProcessor
from ..processor.factory import ProcessorFactory


class ServiceContainer:
   
    def __init__(self, config: 'ServerConfig' = None):
        from .models import ServerConfig
        self.config = config or ServerConfig()
        self._processor_factory = None
        self._session_manager = None
        self._event_handler_factory = None


    def get_processor_factory(self) -> ProcessorFactory:
        if self._processor_factory is None:
            original_use_mock = self.config.use_mock

            self._processor_factory = ProcessorFactory()
            # Restore original use_mock setting
            self.config.use_mock = original_use_mock
        return self._processor_factory
    
    def get_audio_processor(self) -> AudioProcessor:
        """Get or create audio processor with proper dependency injection"""
        return self.get_processor_factory().create_audio_processor()
    

    
    def get_session_manager(self) -> 'SessionManager':
        """Get session manager instance"""
        if self._session_manager is None:
            from ..session import SessionManager
            self._session_manager = SessionManager(self)
        return self._session_manager
    
    def get_event_handler_factory(self) -> 'EventHandlerFactory':
        """Get event handler factory instance"""
        if self._event_handler_factory is None:
            from ..handlers.factory import EventHandlerFactory
            self._event_handler_factory = EventHandlerFactory(self)
        return self._event_handler_factory

service_container = ServiceContainer()

def get_service_container() -> ServiceContainer:
    return service_container
