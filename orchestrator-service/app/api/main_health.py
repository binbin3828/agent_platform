from fastapi import APIRouter
from fastapi.responses import JSONResponse
import signal

router = APIRouter()
draining = False


@router.get("/health")
async def health():
    if draining:
        return JSONResponse(status_code=503, content={"status": "draining"})
    return {"status": "healthy", "service": "orchestrator-service"}


@router.get("/ready")
async def ready():
    if draining:
        return JSONResponse(status_code=503, content={"status": "draining"})
    return {"status": "ready"}
