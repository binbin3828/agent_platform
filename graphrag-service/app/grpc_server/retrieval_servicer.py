import asyncio
import grpc
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared", "proto", "generated", "python"))

import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc
from app.core.rewrite.router import RewriteRouter
from app.core.retrieval.opensearch_retriever import OpenSearchRetriever
from app.core.retrieval.nebula_retriever import NebulaRetriever
from app.core.retrieval.rrf_fusion import WeightedRRFFusion
from app.core.rerank.bge_reranker import BGEReranker, LLMReranker
from app.config.settings import settings


class RetrievalServicer(pb_grpc.RetrievalServiceServicer):
    def __init__(self, os_client, nebula_pool, inference_client):
        self.rewrite_router = RewriteRouter()
        self.os_retriever = OpenSearchRetriever(os_client, settings.opensearch_index_name)
        self.nebula_retriever = NebulaRetriever(nebula_pool, "knowledge_graph_default")
        self.rrf_fusion = WeightedRRFFusion(
            k=settings.retrieval_rrf_k,
            weights={
                "opensearch_vector": 1.0,
                "opensearch_bm25": 0.8,
                "nebula": 0.6,
            },
        )
        self.bge_reranker = BGEReranker(inference_client)
        self.llm_reranker = LLMReranker()
        self.inference_client = inference_client

    async def Retrieve(self, request: pb.RetrieveRequest, context) -> pb.RetrieveResponse:
        try:
            # 1. 改写
            queries = await self.rewrite_router.rewrite(
                request.query,
                request.rewrite_strategy or "auto",
            )

            # 2. 多路并行召回
            all_results = await self._multi_recall(queries, request)

            # 3. RRF 融合
            fused = self.rrf_fusion.fuse(all_results)

            # 4. 精排
            if request.enable_rerank and settings.bge_reranker_enabled:
                fused = await self.bge_reranker.rerank(request.query, fused)
                if settings.llm_reranker_enabled:
                    fused = await self.llm_reranker.rerank(request.query, fused)

            # 5. 构建响应
            top_k = request.top_k or 10
            docs = []
            for doc in fused[:top_k]:
                docs.append(pb.RetrievedDocument(
                    doc_id=doc["doc_id"],
                    content=doc["content"],
                    source=doc["source"],
                    score=doc.get("score", 0.0),
                    rerank_score=doc.get("rerank_score", 0.0),
                ))

            return pb.RetrieveResponse(
                documents=docs,
                rewritten_query=queries[0] if queries else request.query,
            )

        except Exception as e:
            return pb.RetrieveResponse(
                error=pb.common.ErrorDetail(code=30001, message=str(e))
            )

    async def NL2Cypher(self, request: pb.NL2CypherRequest, context) -> pb.NL2CypherResponse:
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("NL2Cypher will be available in v0.2")
        return pb.NL2CypherResponse(
            error=pb.common.ErrorDetail(code=30002, message="NL2Cypher not implemented in MVP")
        )

    async def _multi_recall(self, queries: list[str], request: pb.RetrieveRequest) -> list[list[dict]]:
        all_results = []

        for q in queries:
            try:
                embed_resp = await self.inference_client.embed([q])
                query_vector = list(embed_resp.results[0].vector)
                vector_results, bm25_results = await self.os_retriever.hybrid_search(
                    q, query_vector, top_k=request.top_k or 10,
                )
                all_results.append(vector_results)
                all_results.append(bm25_results)
            except Exception:
                bm25_results = await self.os_retriever.bm25_search(q, top_k=request.top_k or 10)
                all_results.append(bm25_results)

        if request.enable_graph:
            try:
                entities = self._extract_entities(request.query)
                graph_results = await self.nebula_retriever.search_by_entities(entities)
                all_results.append(graph_results)
            except Exception:
                pass

        return all_results

    def _extract_entities(self, query: str) -> list[str]:
        import re
        guillemet = re.findall(r'[""\u201c\u201d]([^""\u201c\u201d]+)[""\u201c\u201d]', query)
        if guillemet:
            return guillemet
        bare = re.findall(r'[\u4e00-\u9fff\w]{2,20}', query)
        return bare[:5]
