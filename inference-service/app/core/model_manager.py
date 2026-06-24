import os
import torch
import logging
from threading import Lock

from app.config.settings import settings

logger = logging.getLogger(__name__)


class ModelManager:
    _instance = None
    _instance_lock = Lock()

    def __new__(cls):
        with cls._instance_lock:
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
        self._model_lock = Lock()

    def _detect_device(self) -> str:
        device = settings.embedding.device
        if device == "cuda" and torch.cuda.is_available():
            if settings.gpu_enabled:
                torch.cuda.set_device(settings.gpu_device_id)
                if settings.gpu_memory_fraction < 1.0:
                    torch.cuda.set_per_process_memory_fraction(settings.gpu_memory_fraction)
            return "cuda"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _resolve_model_path(self, model_name: str, local_path: str = "") -> str:
        if local_path:
            if not os.path.isdir(local_path):
                raise FileNotFoundError(f"Model path not found: {local_path}")
            return local_path

        modelscope_cache = settings.modelscope_cache
        scope_path = os.path.join(modelscope_cache, model_name)
        if os.path.isdir(scope_path):
            logger.info(f"Using cached model: {scope_path}")
            return scope_path

        raise FileNotFoundError(
            f"Model '{model_name}' not found at {scope_path}. "
            f"Please run 'python models/download.py' to download the model."
        )

    def load_models(self):
        from sentence_transformers import SentenceTransformer
        from FlagEmbedding import FlagReranker

        embed_path = self._resolve_model_path(settings.embedding.model_name, settings.embedding.model_path)
        rerank_path = self._resolve_model_path(settings.reranker.model_name, settings.reranker.model_path)

        with self._model_lock:
            logger.info(f"Loading embedding model: {embed_path} on {self.device}")
            self.embedding_model = SentenceTransformer(embed_path, device=self.device)
            self.embedding_model.max_seq_length = settings.embedding.max_length
            self._embedding_model_name = settings.embedding.model_name

            logger.info(f"Loading reranker model: {rerank_path} on {self.device}")
            self.reranker_model = FlagReranker(rerank_path, device=self.device)
            self._reranker_model_name = settings.reranker.model_name

        logger.info("All models loaded successfully")

    def get_embedding_model(self):
        with self._model_lock:
            return self.embedding_model

    def get_reranker_model(self):
        with self._model_lock:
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
            "embedding_model_name": self._embedding_model_name,
            "reranker_model_loaded": self.reranker_model is not None,
            "reranker_model_name": self._reranker_model_name,
            **gpu_info,
        }
