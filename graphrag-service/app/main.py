import asyncio
import sys
import os
import signal
import grpc
from concurrent import futures
from fastapi import FastAPI
import uvicorn

from opensearchpy import AsyncOpenSearch
from nebula3.gclient.net import ConnectionPool
from nebula3.Config import Config as NebulaConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "shared", "proto", "generated", "python"))

import retrieval_pb2_grpc as pb_grpc
from app.grpc_server.retrieval_servicer import RetrievalServicer
from app.clients.inference_client import InferenceClient
from app.api import health, debug
from app.config.settings import settings

app = FastAPI(title="GraphRAG Service")
app.include_router(health.router)
app.include_router(debug.router)

draining = False
os_client: AsyncOpenSearch = None
nebula_pool: ConnectionPool = None
inference_client: InferenceClient = None


def handle_shutdown(signum, frame):
    global draining
    draining = True
    print("GraphRAG service received shutdown signal, draining...")


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


def init_opensearch() -> AsyncOpenSearch:
    return AsyncOpenSearch(
        hosts=[settings.opensearch_host],
        http_auth=(settings.opensearch_user, settings.opensearch_password),
        use_ssl=False,
        verify_certs=False,
    )


def init_nebula() -> ConnectionPool:
    config = NebulaConfig()
    config.max_connection_pool_size = 10
    pool = ConnectionPool()
    pool.init([(settings.nebula_host, settings.nebula_port)], config)
    return pool


async def serve_grpc():
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
    servicer = RetrievalServicer(os_client, nebula_pool, inference_client)
    pb_grpc.add_RetrievalServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{settings.grpc_port}")
    await server.start()
    print(f"gRPC server started on port {settings.grpc_port}")
    await server.wait_for_termination()


async def main():
    global os_client, nebula_pool, inference_client

    os_client = init_opensearch()
    nebula_pool = init_nebula()
    inference_client = InferenceClient(settings.inference_host, settings.inference_grpc_port)

    # 验证连接
    try:
        health_resp = await os_client.cluster.health()
        print(f"OpenSearch connected: {health_resp['status']}")
    except Exception as e:
        print(f"Warning: OpenSearch not available - {e}")

    grpc_task = asyncio.create_task(serve_grpc())
    config = uvicorn.Config(app, host=settings.service_host, port=settings.rest_port)
    server = uvicorn.Server(config)
    rest_task = asyncio.create_task(server.serve())
    await asyncio.gather(grpc_task, rest_task)


if __name__ == "__main__":
    asyncio.run(main())
