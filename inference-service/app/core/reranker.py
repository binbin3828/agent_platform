import asyncio
import time
import logging
from concurrent.futures import ThreadPoolExecutor

from FlagEmbedding import FlagReranker
from app.core.model_manager import ModelManager
from app.core.metrics import (
    rerank_counter,
    rerank_latency,
)

logger = logging.getLogger(__name__)

_rerank_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inf-rerank")


class Reranker:
    def __init__(self):
        self.model: FlagReranker = ModelManager().get_reranker_model()

    async def rerank(self, query: str, documents: list[str], top_k: int = 5) -> list[dict]:
        loop = asyncio.get_event_loop()
        start = time.time()
        device = getattr(self.model, 'device', None)
        device_str = str(device) if device else "cpu"
        try:
            result = await loop.run_in_executor(
                _rerank_executor, self._sync_rerank, query, documents, top_k,
            )
            rerank_counter.labels(device=device_str).inc()
            return result
        finally:
            rerank_latency.labels(device=device_str).observe(time.time() - start)

    def _sync_rerank(self, query: str, documents: list[str], top_k: int) -> list[dict]:
        pairs = [[query, doc] for doc in documents]
        scores = self.model.compute_score(pairs, normalize=True)

        if isinstance(scores, (int, float)):
            scores = [scores]

        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in indexed_scores[:top_k]:
            results.append({
                "index": idx,
                "score": float(score),
                "document": documents[idx],
            })
        return results
