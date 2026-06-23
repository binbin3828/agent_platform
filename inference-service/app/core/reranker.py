import asyncio
from concurrent.futures import ThreadPoolExecutor

from FlagEmbedding import FlagReranker
from app.core.model_manager import ModelManager

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inference-rerank")


class Reranker:
    def __init__(self):
        self.model: FlagReranker = ModelManager().get_reranker_model()

    async def rerank(self, query: str, documents: list[str], top_k: int = 5) -> list[dict]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor, self._sync_rerank, query, documents, top_k,
        )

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
