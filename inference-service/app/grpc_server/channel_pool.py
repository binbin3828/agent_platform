import grpc
from threading import Lock

logger = __import__("logging").getLogger(__name__)


class ChannelPool:
    _channels: dict[str, grpc.aio.Channel] = {}
    _lock = Lock()

    @classmethod
    async def get_channel(cls, target: str) -> grpc.aio.Channel:
        with cls._lock:
            if target not in cls._channels:
                channel = grpc.aio.insecure_channel(
                    target,
                    options=[
                        ("grpc.max_send_message_length", 50 * 1024 * 1024),
                        ("grpc.max_receive_message_length", 50 * 1024 * 1024),
                        ("grpc.keepalive_time_ms", 30000),
                        ("grpc.keepalive_timeout_ms", 10000),
                        ("grpc.keepalive_permit_without_calls", 1),
                        ("grpc.http2.max_pings_without_data", 0),
                        ("grpc.http2.min_time_between_pings_ms", 10000),
                    ],
                )
                cls._channels[target] = channel
            return cls._channels[target]

    @classmethod
    async def close_all(cls):
        with cls._lock:
            for channel in cls._channels.values():
                await channel.close()
            cls._channels.clear()
