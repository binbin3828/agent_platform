from fastapi import APIRouter

router = APIRouter()


@router.get("/api/v1/health")
async def health():
    from app.main import draining
    from fastapi.responses import JSONResponse
    from app.core.model_manager import ModelManager

    if draining:
        return JSONResponse(status_code=503, content={"status": "draining"})
    mm = ModelManager()
    return mm.health_check()


@router.get("/api/v1/ready")
async def ready():
    from app.main import draining
    from fastapi.responses import JSONResponse
    from app.core.model_manager import ModelManager

    if draining:
        return JSONResponse(status_code=503, content={"status": "draining"})
    mm = ModelManager()
    info = mm.health_check()
    if info.get("embedding_model_loaded") and info.get("reranker_model_loaded"):
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "not ready"})
