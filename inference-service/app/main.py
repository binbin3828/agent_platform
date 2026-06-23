import asyncio
import sys
import os
import signal
import grpc
from concurrent import futures
from fastapi import FastAPI
import uvicorn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "shared", "proto", "generated", "python"))

import retrieval_pb2_grpc as pb_grpc
from app.grpc_server.inference_servicer import InferenceServicer
from app.api import health, debug
from app.config.settings import settings

app = FastAPI(title="Inference Service")
app.include_router(health.router)
app.include_router(debug.router)

draining = False


def handle_shutdown(signum, frame):
    global draining
    draining = True
    print("Inference service received shutdown signal, draining...")


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


async def serve_grpc():
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=settings.workers))
    pb_grpc.add_InferenceServiceServicer_to_server(InferenceServicer(), server)
    server.add_insecure_port(f"[::]:{settings.grpc_port}")
    await server.start()
    print(f"gRPC server started on port {settings.grpc_port}")
    await server.wait_for_termination()


async def warmup():
    from app.core.embedder import Embedder
    from app.core.reranker import Reranker
    embedder = Embedder()
    reranker = Reranker()
    await embedder.embed(["warmup"])
    await reranker.rerank("warmup", ["warmup doc"], top_k=1)
    print("Warmup completed")


async def main():
    from app.core.model_manager import ModelManager
    mm = ModelManager()
    mm.load_models()
    print(f"Models loaded on device: {mm.device}")

    await warmup()

    grpc_task = asyncio.create_task(serve_grpc())
    config = uvicorn.Config(
        app,
        host=settings.service_host,
        port=settings.rest_port,
        workers=1,
        timeout_graceful_shutdown=30,
    )
    server = uvicorn.Server(config)
    rest_task = asyncio.create_task(server.serve())
    await asyncio.gather(grpc_task, rest_task)


if __name__ == "__main__":
    asyncio.run(main())
