import grpc
import logging

logger = logging.getLogger(__name__)

from shared.proto.generated.python.retrieval_pb2 import (
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingResult,
    RerankRequest,
    RerankResponse,
    RerankResult,
)
from shared.proto.generated.python.retrieval_pb2_grpc import InferenceServiceServicer


class InferenceServicer(InferenceServiceServicer):
    def __init__(self):
        from app.core.embedder import Embedder
        from app.core.reranker import Reranker
        self.embedder = Embedder()
        self.reranker = Reranker()

    async def Embed(self, request: EmbeddingRequest, context) -> EmbeddingResponse:
        try:
            if not request.texts:
                return EmbeddingResponse(results=[])
            vectors = await self.embedder.embed(list(request.texts))
            results = [EmbeddingResult(vector=vec) for vec in vectors]
            return EmbeddingResponse(results=results)
        except Exception as e:
            logger.error(f"Embed failed: {e}", exc_info=True)
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return EmbeddingResponse()

    async def Rerank(self, request: RerankRequest, context) -> RerankResponse:
        try:
            if not request.documents:
                return RerankResponse(results=[])
            results = await self.reranker.rerank(
                query=request.query,
                documents=list(request.documents),
                top_k=request.top_k or 5,
            )
            return RerankResponse(results=[
                RerankResult(index=r["index"], score=r["score"], document=r["document"])
                for r in results
            ])
        except Exception as e:
            logger.error(f"Rerank failed: {e}", exc_info=True)
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return RerankResponse()

    async def EmbedBatch(self, request: EmbeddingRequest, context) -> EmbeddingResponse:
        try:
            if not request.texts:
                return EmbeddingResponse(results=[])
            vectors = await self.embedder.embed_batch(list(request.texts))
            results = [EmbeddingResult(vector=vec) for vec in vectors]
            return EmbeddingResponse(results=results)
        except Exception as e:
            logger.error(f"EmbedBatch failed: {e}", exc_info=True)
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return EmbeddingResponse()

    async def RerankBatch(self, request: RerankRequest, context) -> RerankResponse:
        return await self.Rerank(request, context)
