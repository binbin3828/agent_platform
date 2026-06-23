from app.clients.inference_client import InferenceClient
from app.config.settings import settings


class BGEReranker:
    def __init__(self, inference_client: InferenceClient):
        self.client = inference_client
        self.top_k = settings.bge_reranker_top_k

    async def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        doc_texts = [d["content"] for d in documents]

        response = await self.client.rerank(
            query=query,
            documents=doc_texts,
            top_k=self.top_k,
        )

        reranked = []
        for result in response.results:
            idx = result.index
            if idx < len(documents):
                doc = documents[idx].copy()
                doc["rerank_score"] = result.score
                reranked.append(doc)

        return reranked


class LLMReranker:
    """LLM兜底精排 (v0.2 实现)"""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    async def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        return documents
