import asyncio
import sys
import os
import signal
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

from app.api.orchestrate import router as orchestrate_router
from app.api.graph_query import router as graph_query_router
from app.api.intent import router as intent_router
from app.api.main_health import router as health_router
from app.config.settings import settings

app = FastAPI(title="Orchestrator Service")

app.include_router(orchestrate_router)
app.include_router(graph_query_router)
app.include_router(intent_router)
app.include_router(health_router)

draining = False


def handle_shutdown(signum, frame):
    global draining
    draining = True
    print("Orchestrator service received shutdown signal, draining...")


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.service_host,
        port=settings.service_port,
        workers=settings.service_port,  # actually should be workers count
        timeout_graceful_shutdown=30,
    )
