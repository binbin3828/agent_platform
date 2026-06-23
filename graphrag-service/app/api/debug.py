import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared", "proto", "generated", "python"))

from fastapi import APIRouter
from pydantic import BaseModel
from app.core.rewrite.router import RewriteRouter

router = APIRouter(prefix="/api/v1/debug", tags=["debug"])


class RewriteRequest(BaseModel):
    query: str
    strategy: str = "auto"


class RewriteResponse(BaseModel):
    rewritten_queries: list[str]


@router.post("/rewrite", response_model=RewriteResponse)
async def debug_rewrite(req: RewriteRequest):
    router_instance = RewriteRouter()
    queries = await router_instance.rewrite(req.query, req.strategy)
    return RewriteResponse(rewritten_queries=queries)


@router.get("/index/stats")
async def debug_index_stats():
    return {"message": "index stats endpoint"}
