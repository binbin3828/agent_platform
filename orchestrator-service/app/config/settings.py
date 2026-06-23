from pydantic_settings import BaseSettings


class LLMConfig(BaseSettings):
    provider: str = "deepseek"
    model: str = "deepseek-v4-pro"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: int = 30


class Settings(BaseSettings):
    service_name: str = "orchestrator-service"
    service_host: str = "0.0.0.0"
    service_port: int = 8000

    llm: LLMConfig = LLMConfig()

    max_reflection_rounds: int = 3
    sufficiency_threshold: float = 0.7
    handoff_enabled: bool = False

    graphrag_host: str = "localhost"
    graphrag_grpc_port: int = 8003
    graphrag_timeout: int = 10

    inference_host: str = "localhost"
    inference_grpc_port: int = 8005

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_db: int = 1
    redis_session_ttl: int = 3600

    gateway_url: str = "http://localhost:8080"

    hallucination_enabled: bool = True
    llm_budget_enabled: bool = False
    langfuse_enabled: bool = False

    log_level: str = "info"

    class Config:
        env_file = ".env"
        env_prefix = "ORCH_"


settings = Settings()
