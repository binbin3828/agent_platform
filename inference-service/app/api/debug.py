from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1/debug", tags=["debug"])


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., description="待向量化的文本列表", min_length=1)


class EmbedResponse(BaseModel):
    results: list[dict]


class RerankRequest(BaseModel):
    query: str = Field(..., description="查询文本")
    documents: list[str] = Field(..., description="待排序文档列表", min_length=1)
    top_k: int = Field(5, description="返回top-k结果", ge=1, le=100)


class RerankResponse(BaseModel):
    results: list[dict]


@router.post("/embed", response_model=EmbedResponse)
async def debug_embed(req: EmbedRequest):
    from app.core.embedder import Embedder
    embedder = Embedder()
    vectors = await embedder.embed(req.texts)
    results = [
        {"index": i, "vector": v, "dimension": len(v)}
        for i, v in enumerate(vectors)
    ]
    return EmbedResponse(results=results)


@router.post("/rerank", response_model=RerankResponse)
async def debug_rerank(req: RerankRequest):
    from app.core.reranker import Reranker
    reranker = Reranker()
    results = await reranker.rerank(req.query, req.documents, req.top_k)
    return RerankResponse(results=results)
