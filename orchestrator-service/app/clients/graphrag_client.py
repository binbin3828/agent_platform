import grpc
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared", "proto", "generated", "python"))

import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc


class GraphRAGClient:
    def __init__(self, host: str, port: int):
        self.channel = grpc.aio.insecure_channel(f"{host}:{port}")
        self.stub = pb_grpc.RetrievalServiceStub(self.channel)

    async def retrieve(self, query: str, rewrite_strategy: str = "auto",
                       top_k: int = 10, enable_graph: bool = True,
                       enable_rerank: bool = True, session_id: str = "") -> pb.RetrieveResponse:
        request = pb.RetrieveRequest(
            query=query,
            rewrite_strategy=rewrite_strategy,
            top_k=top_k,
            enable_graph=enable_graph,
            enable_rerank=enable_rerank,
            session_id=session_id,
        )
        return await self.stub.Retrieve(request)

    async def close(self):
        await self.channel.close()
