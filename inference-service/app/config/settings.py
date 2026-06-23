from pydantic_settings import BaseSettings


class EmbeddingConfig(BaseSettings):
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"
    max_batch_size: int = 64
    max_length: int = 512
    normalize: bool = True
    dimension: int = 1024


class RerankerConfig(BaseSettings):
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    max_batch_size: int = 32
    max_length: int = 512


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

    log_level: str = "info"

    class Config:
        env_file = ".env"
        env_prefix = "INF_"


settings = Settings()
