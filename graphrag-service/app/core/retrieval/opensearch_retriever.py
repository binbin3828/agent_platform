import asyncio
from opensearchpy import AsyncOpenSearch
from app.config.settings import settings


class OpenSearchRetriever:
    def __init__(self, client: AsyncOpenSearch, index_name: str):
        self.client = client
        self.index_name = index_name
        self.vector_field = "embedding"
        self.bm25_field = "content"

    async def vector_search(self, query_vector: list[float], top_k: int = 10) -> list[dict]:
        body = {
            "size": top_k,
            "query": {
                "knn": {
                    self.vector_field: {
                        "vector": query_vector,
                        "k": top_k,
                    }
                }
            },
            "_source": {"excludes": [self.vector_field]},
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp, "opensearch_vector")

    async def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        body = {
            "size": top_k,
            "query": {
                "match": {
                    self.bm25_field: {
                        "query": query,
                        "operator": "or",
                    }
                }
            },
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp, "opensearch_bm25")

    async def hybrid_search(self, query: str, query_vector: list[float], top_k: int = 10) -> tuple[list[dict], list[dict]]:
        vector_task = self.vector_search(query_vector, top_k)
        bm25_task = self.bm25_search(query, top_k)
        vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)
        return vector_results, bm25_results

    def _parse_hits(self, resp: dict, source_tag: str) -> list[dict]:
        results = []
        for hit in resp["hits"]["hits"]:
            results.append({
                "doc_id": hit["_id"],
                "content": hit["_source"].get(self.bm25_field, ""),
                "source": source_tag,
                "score": hit["_score"] or 0.0,
                "metadata": {k: v for k, v in hit["_source"].items()
                             if k not in [self.bm25_field, self.vector_field]},
            })
        return results
