import asyncio
import websockets
import json
import soundfile as sf
import numpy as np
from pydub import AudioSegment
import io
import time
import os
from abc import ABC, abstractmethod
from typing import List, AsyncIterator, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 单一职责：音频处理
class AudioProcessor:
    """负责音频文件处理和格式转换"""
    
    def load_audio(self, file_path: str) -> tuple[np.ndarray, int]:
        """加载音频文件并返回音频数据和采样率"""
        try:
            audio = AudioSegment.from_file(file_path)
            
            # 确保采样率为16kHz，单声道
            if audio.frame_rate != 16000:
                audio = audio.set_frame_rate(16000)
            if audio.channels > 1:
                audio = audio.set_channels(1)
            
            # 转换为numpy数组
            samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
            samples = samples / 32768.0  # 归一化到[-1, 1]
            
            return samples, 16000
        except Exception as e:
            raise RuntimeError(f"音频加载失败: {e}")
    
    def convert_to_chunks(self, audio_data: np.ndarray, sample_rate: int, 
                         chunk_duration: float = 0.1) -> List[bytes]:
        """将音频数据分割为WAV格式的块"""
        chunk_size = int(chunk_duration * sample_rate)
        chunks = []
        
        for i in range(0, len(audio_data), chunk_size):
            chunk = audio_data[i:i + chunk_size]
            wav_bytes = self._audio_to_wav_bytes(chunk, sample_rate)
            chunks.append(wav_bytes)
        
        return chunks
    
    def _audio_to_wav_bytes(self, audio_chunk: np.ndarray, sample_rate: int) -> bytes:
        """将音频块转换为WAV格式的字节数据"""
        buffer = io.BytesIO()
        sf.write(buffer, audio_chunk, sample_rate, format='WAV')
        buffer.seek(0)
        wav_bytes = buffer.read()
        buffer.close()
        return wav_bytes


# 单一职责：WebSocket通信
class WebSocketClient:
    """负责WebSocket连接和消息传输"""
    
    def __init__(self):
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
    
    async def connect(self, url: str) -> bool:
        """建立WebSocket连接"""
        try:
            self.websocket = await websockets.connect(url)
            print(f"✅ 已连接到服务器: {url}")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    async def send_json(self, data: dict):
        """发送JSON消息"""
        if not self.websocket:
            raise RuntimeError("WebSocket未连接")
        await self.websocket.send(json.dumps(data))
    
    async def send_binary(self, data: bytes):
        """发送二进制数据"""
        if not self.websocket:
            raise RuntimeError("WebSocket未连接")
        await self.websocket.send(data)
    
    async def receive_messages(self) -> AsyncIterator[dict]:
        """接收服务器消息"""
        if not self.websocket:
            return
        
        try:
            async for message in self.websocket:
                try:
                    data = json.loads(message)
                    yield data
                except json.JSONDecodeError:
                    print(f"📨 收到非JSON消息: {message}")
        except websockets.exceptions.ConnectionClosed:
            print("🔌 WebSocket连接已关闭")
        except Exception as e:
            print(f"❌ 接收消息失败: {e}")
    
    async def close(self):
        """关闭连接"""
        if self.websocket:
            await self.websocket.close()
            print("🔌 连接已关闭")


# 单一职责：实时语音协议管理
class RealtimeProtocol:
    """负责实时语音识别协议的管理"""
    
    def __init__(self, ws_client: WebSocketClient):
        self.ws_client = ws_client
    
    async def configure(self, config: dict):
        """发送配置事件"""
        config_event = {
            "type": "configure",
            "config": config
        }
        await self.ws_client.send_json(config_event)
        print("⚙️ 已发送配置事件")
    
    async def start_stream(self):
        """发送开始流事件"""
        start_event = {"type": "start_stream"}
        await self.ws_client.send_json(start_event)
        print("▶️ 已发送开始流事件")
    
    async def send_audio_chunk(self, audio_data: bytes):
        """发送音频数据块（包装为JSON格式）"""
        import base64
        audio_event = {
            "type": "audio_data",
            "data": base64.b64encode(audio_data).decode('utf-8'),
            "is_final": False
        }
        await self.ws_client.send_json(audio_event)
    
    async def stop_stream(self):
        """发送停止流事件"""
        stop_event = {"type": "stop_stream"}
        await self.ws_client.send_json(stop_event)
        print("⏹️ 已发送停止流事件")


# 单一职责：消息处理
class MessageHandler:
    """负责处理服务器返回的消息"""
    
    def handle_message(self, data: dict):
        """处理服务器消息"""
        logger.info(f"收到消息: {data}")
        message_type = data.get("type")
        
        if message_type == "transcription":
            self._handle_transcription(data)
        elif message_type == "configured":
            self._handle_status(data, "配置")
        elif message_type == "stream_started":
            self._handle_status(data, "流开始")
        elif message_type == "stream_stopped":
            self._handle_status(data, "流停止")
        elif message_type == "error":
            self._handle_error(data)
        else:
            print(f"📨 收到其他类型消息: {message_type} - {data}")
    
    def _handle_transcription(self, data: dict):
        """处理转录结果"""
        transcription_data = data.get("data", {})
        text = transcription_data.get("text", "")
        is_final = transcription_data.get("is_final", False)
        timestamps = transcription_data.get("timestamps", [])
        
        status = "✅ 最终结果" if is_final else "🔄 实时结果"
        print(f"{status}: {text}")
        if timestamps:
            print(f"   时间戳: {timestamps}")
    
    def _handle_status(self, data: dict, operation: str):
        """处理状态消息"""
        success = data.get("success", True)
        message = data.get("message", "")
        status = "✅" if success else "❌"
        print(f"{status} {operation}: {message}")
    
    def _handle_error(self, data: dict):
        """处理错误消息"""
        error_code = data.get("error_code", "UNKNOWN")
        message = data.get("message", "")
        print(f"❌ 错误 [{error_code}]: {message}")


# 组合器：协调所有组件
class RealtimeAudioClient:
    """实时音频识别客户端的主要协调器"""
    
    def __init__(self, server_url: str):
        self.server_url = server_url
        self.audio_processor = AudioProcessor()
        self.ws_client = WebSocketClient()
        self.protocol = RealtimeProtocol(self.ws_client)
        self.message_handler = MessageHandler()
    
    async def run(self, audio_file_path: str):
        """运行客户端"""
        # 1. 建立连接
        if not await self.ws_client.connect(self.server_url):
            return
        
        try:
            # 2. 处理音频文件
            print("📁 正在处理音频文件...")
            audio_data, sample_rate = self.audio_processor.load_audio(audio_file_path)
            chunks = self.audio_processor.convert_to_chunks(audio_data, sample_rate)
            print(f"📁 音频文件已分割为 {len(chunks)} 个块")
            
            # 4. 配置会话
            await self.protocol.configure({
                "sample_rate": 16000,
                "chunk_duration": 0.1,
                "enable_vad": True,
                "vad_threshold": 0.5,
                "vad_min_silence_duration_ms": 550,
                "use_mock": True
            })
            await asyncio.sleep(0.5)
            
            receive_task = asyncio.create_task(self._receive_messages())
            
            # 5. 开始流
            await self.protocol.start_stream()
            await asyncio.sleep(0.5)
            
            # 6. 发送音频数据
            print("🎵 开始发送音频数据...")
            for i, chunk in enumerate(chunks):
                await self.protocol.send_audio_chunk(chunk)
                logger.info(f"📤 已发送第 {i+1}/{len(chunks)} 个音频块")
                await asyncio.sleep(0.1)
            
            # 7. 停止流
            await self.protocol.stop_stream()
            
            # 8. 等待最终结果
            print("⏳ 等待最终识别结果...")
            await asyncio.sleep(3)
            
        finally:
            await self.ws_client.close()
    
    async def _receive_messages(self):
        """接收并处理服务器消息"""
        print("📡 开始接收服务器消息...")
        async for message in self.ws_client.receive_messages():
            self.message_handler.handle_message(message)


# 保持向后兼容的旧类（已废弃）
class AudioWebSocketClient:
    def __init__(self, server_url, audio_file_path):
        self.server_url = server_url
        self.audio_file_path = audio_file_path
        self.websocket = None
        
    async def connect(self):
        """建立WebSocket连接"""
        try:
            self.websocket = await websockets.connect(self.server_url)
            print(f"✅ 已连接到服务器: {self.server_url}")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    def convert_audio_to_wav_chunks(self, chunk_duration_ms=100):
        """将音频文件转换为WAV格式的块"""
        try:
            # 加载音频文件
            audio = AudioSegment.from_file(self.audio_file_path)
            
            # 确保采样率为16kHz
            if audio.frame_rate != 16000:
                audio = audio.set_frame_rate(16000)
            
            # 转换为单声道
            if audio.channels > 1:
                audio = audio.set_channels(1)
            
            # 分割成块
            chunks = []
            for i in range(0, len(audio), chunk_duration_ms):
                chunk = audio[i:i + chunk_duration_ms]
                
                buffer = io.BytesIO()
                chunk.export(buffer, format="mp3", bitrate="128k")
                chunks.append({
                    "type": "audio_data",
                    "data": buffer.getvalue(),
                    "is_final": False
                })
                buffer.close()
            
            print(f"📁 音频文件已分割为 {len(chunks)} 个块")
            return chunks
            
        except Exception as e:
            print(f"❌ 音频处理失败: {e}")
            return []
    
    async def send_audio_chunks(self, chunks):
        """发送音频块"""
        if not self.websocket:
            print("❌ WebSocket未连接")
            return
        
        print("🎵 开始发送音频数据...")
        
        for i, chunk in enumerate(chunks):
            try:
                await self.websocket.send(json.dumps(chunk))
                print(f"📤 已发送第 {i+1}/{len(chunks)} 个音频块")
                await asyncio.sleep(0.1)  # 模拟实时发送
            except Exception as e:
                print(f"❌ 发送失败: {e}")
                break
    
    async def receive_messages(self):
        """接收服务器消息"""
        if not self.websocket:
            return
        
        print("📡 开始接收服务器消息...")
        
        try:
            async for message in self.websocket:
                try:
                    data = json.loads(message)
                    self.handle_message(data)
                except json.JSONDecodeError:
                    print(f"📨 收到非JSON消息: {message}")
        except websockets.exceptions.ConnectionClosed:
            print("🔌 WebSocket连接已关闭")
        except Exception as e:
            print(f"❌ 接收消息失败: {e}")
    
    def handle_message(self, data):
        """处理服务器消息"""
        if data.get("type") == "transcription":
            text = data["data"]["text"]
            is_final = data["data"]["is_final"]
            timestamps = data["data"]["timestamps"]
            
            status = "✅ 最终结果" if is_final else "🔄 实时结果"
            print(f"{status}: {text}")
            print(f"   时间戳: {timestamps}")
            
        elif data.get("type") == "VADEvent":
            is_active = data["is_active"]
            status = "🎤 检测到语音" if is_active else "🔇 语音结束"
            print(f"VAD: {status}")
        else:
            print(f"📨 收到其他类型消息: {data.get('type')} - {data}")
    
    async def send_configure_event(self):
        """发送配置事件"""
        config_event = {
            "type": "configure",
            "config": {
                "sample_rate": 16000,
                "chunk_duration": 0.1,
                "enable_vad": True,
                "vad_threshold": 0.5,
                "vad_min_silence_duration_ms": 550
            }
        }
        await self.websocket.send(json.dumps(config_event))
        print("⚙️ 已发送配置事件")
    
    async def send_start_stream_event(self):
        """发送开始流事件"""
        start_event = {"type": "start_stream"}
        await self.websocket.send(json.dumps(start_event))
        print("▶️ 已发送开始流事件")
    
    async def send_stop_stream_event(self):
        """发送停止流事件"""
        stop_event = {"type": "stop_stream"}
        await self.websocket.send(json.dumps(stop_event))
        print("⏹️ 已发送停止流事件")
    
    async def run(self):
        """运行客户端"""
        # 连接服务器
        if not await self.connect():
            return
        
        # 转换音频文件
        chunks = self.convert_audio_to_wav_chunks()
        if not chunks:
            return
        
        # 创建接收消息的任务
        receive_task = asyncio.create_task(self.receive_messages())
        
        # 发送配置事件
        await self.send_configure_event()
        await asyncio.sleep(0.5)  # 等待配置完成
        
        # 发送开始流事件
        await self.send_start_stream_event()
        await asyncio.sleep(0.5)  # 等待流开始
        
        # 发送音频数据
        await self.send_audio_chunks(chunks)
        
        # 发送停止流事件
        await self.send_stop_stream_event()
        
        # 等待一段时间接收最终结果
        print("⏳ 等待最终识别结果...")
        await asyncio.sleep(5)
        
        # 关闭连接
        if self.websocket:
            await self.websocket.close()
            print("🔌 连接已关闭")

# 使用示例
async def main():
    # 配置参数
    server_url = "ws://localhost:8082"
    
    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    audio_file_path = os.path.join(current_dir, "data", "test_16k.wav")
    
    # 使用新的优化架构
    client = RealtimeAudioClient(server_url)
    await client.run(audio_file_path)
    

if __name__ == "__main__":
    asyncio.run(main())