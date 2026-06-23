from fastapi import APIRouter

router = APIRouter()


@router.get("/api/v1/health")
async def health():
    from app.core.model_manager import ModelManager
    mm = ModelManager()
    return mm.health_check()


@router.get("/api/v1/ready")
async def ready():
    from app.core.model_manager import ModelManager
    mm = ModelManager()
    info = mm.health_check()
    if info.get("embedding_model_loaded") and info.get("reranker_model_loaded"):
        return {"status": "ready"}
    return {"status": "not ready"}, 503
