import asyncio
import sys
import os
import signal
import logging
import time
import grpc
from concurrent import futures
from fastapi import FastAPI
import uvicorn

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_proto_path = os.path.join(_project_root, "shared", "proto", "generated", "python")
for p in (_proto_path, _project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

from prometheus_client import start_http_server

from app.config.settings import settings
from app.core.model_manager import ModelManager
from app.grpc_server.inference_servicer import InferenceServicer
from app.api import health, debug

app = FastAPI(title="Inference Service", version="1.0.0")
app.include_router(health.router)
app.include_router(debug.router)

draining = False


def handle_shutdown(signum, frame):
    global draining
    draining = True
    logger.info("Inference service received shutdown signal, draining...")


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


async def serve_grpc():
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=settings.grpc_workers))
    from shared.proto.generated.python.retrieval_pb2_grpc import add_InferenceServiceServicer_to_server
    add_InferenceServiceServicer_to_server(InferenceServicer(), server)
    server.add_insecure_port(f"[::]:{settings.grpc_port}")
    await server.start()
    logger.info(f"gRPC server started on port {settings.grpc_port}")
    await server.wait_for_termination()


async def warmup():
    from app.core.embedder import Embedder
    from app.core.reranker import Reranker

    logger.info("Warming up models...")
    embedder = Embedder()
    reranker = Reranker()
    await embedder.embed(["warmup text for model initialization"])
    await reranker.rerank("warmup", ["warmup document for model initialization"], top_k=1)
    logger.info("Warmup completed")


async def gpu_cache_cleanup():
    import torch
    while True:
        await asyncio.sleep(settings.gpu_cache_cleanup_interval)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleaned")


def start_metrics_server():
    try:
        start_http_server(settings.metrics_port, addr="0.0.0.0")
        logger.info(f"Prometheus metrics server started on port {settings.metrics_port}")
    except Exception as e:
        logger.warning(f"Failed to start metrics server: {e}")


async def main():
    global draining

    mm = ModelManager()
    mm.load_models()
    logger.info(f"Models loaded on device: {mm.device}")

    await warmup()

    start_metrics_server()

    if mm.device == "cuda":
        gpu_task = asyncio.create_task(gpu_cache_cleanup())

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
