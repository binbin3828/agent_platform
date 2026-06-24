import os

from pydantic_settings import BaseSettings

_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
)


class EmbeddingConfig(BaseSettings):
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"
    max_batch_size: int = 64
    max_length: int = 512
    normalize: bool = True
    dimension: int = 1024
    model_path: str = ""  # 本地模型路径，优先级高于 model_name


class RerankerConfig(BaseSettings):
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    max_batch_size: int = 32
    max_length: int = 512
    model_path: str = ""  # 本地模型路径，优先级高于 model_name


class Settings(BaseSettings):
    service_name: str = "inference-service"
    service_host: str = "0.0.0.0"
    rest_port: int = 8004
    grpc_port: int = 8005
    metrics_port: int = 8006
    grpc_workers: int = 10
    inference_threads: int = 4

    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()

    gpu_enabled: bool = False
    gpu_device_id: int = 0
    gpu_memory_fraction: float = 0.8

    model_hot_swap_enabled: bool = False
    gpu_cache_cleanup_interval: int = 300

    modelscope_cache: str = _MODELS_DIR  # 模型缓存目录，默认 ./models/

    log_level: str = "info"

    class Config:
        env_file = ".env"
        env_prefix = "INF_"


settings = Settings()

