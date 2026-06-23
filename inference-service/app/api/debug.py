from fastapi import APIRouter
from pydantic import BaseModel
from app.core.embedder import Embedder
from app.core.reranker import Reranker

router = APIRouter(prefix="/api/v1/debug", tags=["debug"])


class EmbedRequest(BaseModel):
    texts: list[str]


class EmbedResponse(BaseModel):
    results: list[dict]


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_k: int = 5


class RerankResponse(BaseModel):
    results: list[dict]


@router.post("/embed", response_model=EmbedResponse)
async def debug_embed(req: EmbedRequest):
    embedder = Embedder()
    vectors = await embedder.embed(req.texts)
    results = [
        {"index": i, "vector": v, "dimension": len(v)}
        for i, v in enumerate(vectors)
    ]
    return EmbedResponse(results=results)


@router.post("/rerank", response_model=RerankResponse)
async def debug_rerank(req: RerankRequest):
    reranker = Reranker()
    results = await reranker.rerank(req.query, req.documents, req.top_k)
    return RerankResponse(results=results)
