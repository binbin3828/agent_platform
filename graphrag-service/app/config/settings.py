from pydantic_settings import BaseSettings


class LLMConfig(BaseSettings):
    provider: str = "deepseek"
    model: str = "deepseek-v4-pro"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 30


class Settings(BaseSettings):
    service_name: str = "graphrag-service"
    service_host: str = "0.0.0.0"
    rest_port: int = 8002
    grpc_port: int = 8003

    llm: LLMConfig = LLMConfig()

    opensearch_host: str = "http://localhost:9200"
    opensearch_user: str = "admin"
    opensearch_password: str = "admin"
    opensearch_index_name: str = "knowledge_base"
    opensearch_vector_dim: int = 1024

    nebula_host: str = "localhost"
    nebula_port: int = 9669
    nebula_user: str = "root"
    nebula_password: str = "nebula"
    nebula_max_hops: int = 2

    inference_host: str = "localhost"
    inference_grpc_port: int = 8005
    inference_timeout: int = 5

    rewrite_default_strategy: str = "auto"
    rewrite_hyde_enabled: bool = True
    rewrite_multi_query_enabled: bool = True
    rewrite_multi_query_num: int = 3
    rewrite_step_back_enabled: bool = True

    retrieval_top_k: int = 10
    retrieval_rrf_k: int = 60
    retrieval_min_score: float = 0.3

    bge_reranker_enabled: bool = True
    bge_reranker_top_k: int = 5
    llm_reranker_enabled: bool = False
    llm_reranker_threshold: float = 0.5

    nl2cypher_enabled: bool = False
    nl2cypher_max_retries: int = 3

    gateway_url: str = "http://localhost:8080"

    log_level: str = "info"

    class Config:
        env_file = ".env"
        env_prefix = "GRAPHRAG_"


settings = Settings()
