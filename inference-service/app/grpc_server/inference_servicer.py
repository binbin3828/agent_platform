import grpc
from concurrent import futures

import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc
from app.core.embedder import Embedder
from app.core.reranker import Reranker


class InferenceServicer(pb_grpc.InferenceServiceServicer):
    def __init__(self):
        self.embedder = Embedder()
        self.reranker = Reranker()

    async def Embed(self, request: pb.EmbeddingRequest, context) -> pb.EmbeddingResponse:
        try:
            vectors = await self.embedder.embed(list(request.texts))
            results = [pb.EmbeddingResult(vector=vec) for vec in vectors]
            return pb.EmbeddingResponse(results=results)
        except Exception as e:
            return pb.EmbeddingResponse(
                error=pb.common.ErrorDetail(code=40002, message=str(e))
            )

    async def Rerank(self, request: pb.RerankRequest, context) -> pb.RerankResponse:
        try:
            results = await self.reranker.rerank(
                query=request.query,
                documents=list(request.documents),
                top_k=request.top_k or 5,
            )
            return pb.RerankResponse(
                results=[
                    pb.RerankResult(index=r["index"], score=r["score"], document=r["document"])
                    for r in results
                ]
            )
        except Exception as e:
            return pb.RerankResponse(
                error=pb.common.ErrorDetail(code=40002, message=str(e))
            )

    async def EmbedBatch(self, request: pb.EmbeddingRequest, context) -> pb.EmbeddingResponse:
        try:
            vectors = await self.embedder.embed_batch(list(request.texts))
            results = [pb.EmbeddingResult(vector=vec) for vec in vectors]
            return pb.EmbeddingResponse(results=results)
        except Exception as e:
            return pb.EmbeddingResponse(
                error=pb.common.ErrorDetail(code=40002, message=str(e))
            )

    async def RerankBatch(self, request: pb.RerankRequest, context) -> pb.RerankResponse:
        return await self.Rerank(request, context)
