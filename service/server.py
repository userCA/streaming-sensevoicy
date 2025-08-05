"""Main WebSocket server implementation with pure websockets package"""

import json
import logging
import asyncio
from typing import Optional
import websockets
from websockets.server import WebSocketServerProtocol
from websockets.exceptions import ConnectionClosed, WebSocketException

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

from .core.models import ServerConfig, EventType, ErrorEvent
from .handlers.factory import EventHandlerFactory
from .core.base import get_service_container


class WebSocketMessageRouter:
    """WebSocket message router that separates JSON and binary message handling"""
    
    def __init__(self, event_factory: EventHandlerFactory):
        self.event_factory = event_factory
    
    async def _handle_json_message(self, text: str, session: 'Session'):
        """Handle JSON event messages"""
        try:
            event_data = json.loads(text)
            event_type = EventType(event_data.get("type"))
            
            logger.info(f"Received event: {event_type}")
            handler = self.event_factory.get_handler(event_type)
            
            if handler:
                await handler.handle(event_data, session)
            else:
                await session.send_event(ErrorEvent(
                    error_code="UNKNOWN_EVENT",
                    message=f"Unknown event type: {event_type}"
                ))
                
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            await session.send_event(ErrorEvent(
                error_code="INVALID_JSON",
                message="Invalid JSON format"
            ))
        except ValueError as e:
            logger.error(f"Event type error: {e}")
            await session.send_event(ErrorEvent(
                error_code="INVALID_EVENT_TYPE",
                message="Invalid event type"
            ))
    
    def _is_websocket_disconnected(self, error: Exception) -> bool:
        """Check if error is caused by WebSocket disconnection"""
        error_str = str(error).lower()
        return any(keyword in error_str for keyword in 
                  ["disconnect", "closed", "connection", "reset"])


async def handle_websocket_connection(websocket: WebSocketServerProtocol, path: str):
    """Handle WebSocket connection with pure websockets implementation"""
    service_container = get_service_container()
    
    session_manager = service_container.get_session_manager()
    event_factory = service_container.get_event_handler_factory()
    message_router = WebSocketMessageRouter(event_factory)
    
    session: Optional['Session'] = None
    
    try:
        # Create session with websocket
        session = session_manager.create_session(websocket)
        logger.info(f"WebSocket session {session.session_id} established")
        
        # Handle messages
        async for message in websocket:
            try:
                if isinstance(message, str):
                    await message_router._handle_json_message(message, session)
                else:
                    logger.warning(f"Unknown message type: {type(message)}")
            except Exception as e:
                logger.error(f"Message handling error: {e}")
                if not message_router._is_websocket_disconnected(e):
                    try:
                        await session.send_event(ErrorEvent(
                            error_code="MESSAGE_PROCESSING_ERROR",
                            message=str(e)
                        ))
                    except Exception:
                        # Ignore errors when sending error events
                        pass
                        
    except ConnectionClosed:
        logger.info(f"WebSocket disconnected for session {session.session_id if session else 'unknown'}")
    except WebSocketException as e:
        logger.error(f"WebSocket error: {e}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    finally:
        if session:
            await session_manager.close_session(session.session_id)


def run_server():
    """Run the WebSocket server with pure websockets implementation"""
    # 配置日志等级为info
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    config = ServerConfig()
    
    logger.info(f"Starting WebSocket server on {config.host}:{config.port}")
    logger.info(f"Model: {config.model_path}, Device: {config.device}")
    
    # Start WebSocket server
    start_server = websockets.serve(
        handle_websocket_connection,
        config.host,
        config.port,
        ping_interval=20,
        ping_timeout=10,
        close_timeout=10
    )
    
    logger.info(f"WebSocket server started at ws://{config.host}:{config.port}")
    
    # Run the event loop
    asyncio.get_event_loop().run_until_complete(start_server)
    asyncio.get_event_loop().run_forever()


if __name__ == "__main__":
    run_server()
