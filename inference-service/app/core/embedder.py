import asyncio
import time
import logging
from concurrent.futures import ThreadPoolExecutor

from sentence_transformers import SentenceTransformer
from app.core.model_manager import ModelManager
from app.core.metrics import (
    embed_counter,
    embed_latency,
)

logger = logging.getLogger(__name__)

_embed_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inf-embed")


class Embedder:
    def __init__(self):
        self.model: SentenceTransformer = ModelManager().get_embedding_model()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        start = time.time()
        device_str = str(self.model.device)
        try:
            result = await loop.run_in_executor(_embed_executor, self._sync_embed, texts)
            embed_counter.labels(device=device_str).inc()
            return result
        finally:
            embed_latency.labels(device=device_str).observe(time.time() - start)

    def _sync_embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        return embeddings.tolist()

    async def embed_batch(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        start = time.time()
        try:
            result = await loop.run_in_executor(_embed_executor, self._sync_embed_batch, texts, batch_size)
            embed_counter.labels(device=self.model.device.type).inc()
            return result
        finally:
            embed_latency.labels(device=self.model.device.type).observe(time.time() - start)

    def _sync_embed_batch(self, texts: list[str], batch_size: int) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.extend(embeddings.tolist())
        return all_embeddings
