import torch
from threading import Lock

from app.config.settings import settings


class ModelManager:
    _instance = None
    _lock = Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.device = self._detect_device()
        self.embedding_model = None
        self.reranker_model = None
        self._embedding_model_name = ""
        self._reranker_model_name = ""

    def _detect_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load_models(self):
        from sentence_transformers import SentenceTransformer
        from FlagEmbedding import FlagReranker

        self.embedding_model = SentenceTransformer(
            settings.embedding.model_name,
            device=self.device,
        )
        self.embedding_model.max_seq_length = settings.embedding.max_length
        self._embedding_model_name = settings.embedding.model_name

        self.reranker_model = FlagReranker(
            settings.reranker.model_name,
            device=self.device,
        )
        self._reranker_model_name = settings.reranker.model_name

    def get_embedding_model(self):
        return self.embedding_model

    def get_reranker_model(self):
        return self.reranker_model

    def health_check(self) -> dict:
        gpu_info = {}
        if torch.cuda.is_available():
            gpu_info = {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2),
                "gpu_memory_total_mb": round(torch.cuda.get_device_properties(0).total_mem / 1024**2),
            }

        return {
            "status": "healthy",
            "device": self.device,
            "embedding_model_loaded": self.embedding_model is not None,
            "reranker_model_loaded": self.reranker_model is not None,
            **gpu_info,
        }
