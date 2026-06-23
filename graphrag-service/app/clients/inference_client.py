import grpc
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared", "proto", "generated", "python"))

import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc


class InferenceClient:
    def __init__(self, host: str, port: int):
        self.target = f"{host}:{port}"
        self.channel = grpc.aio.insecure_channel(self.target)
        self.stub = pb_grpc.InferenceServiceStub(self.channel)

    async def embed(self, texts: list[str]) -> pb.EmbeddingResponse:
        request = pb.EmbeddingRequest(texts=texts)
        return await self.stub.Embed(request)

    async def rerank(self, query: str, documents: list[str], top_k: int = 5) -> pb.RerankResponse:
        request = pb.RerankRequest(query=query, documents=documents, top_k=top_k)
        return await self.stub.Rerank(request)

    async def embed_batch(self, texts: list[str]) -> pb.EmbeddingResponse:
        request = pb.EmbeddingRequest(texts=texts)
        return await self.stub.EmbedBatch(request)

    async def close(self):
        await self.channel.close()
