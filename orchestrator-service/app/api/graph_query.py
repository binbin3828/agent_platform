from fastapi import APIRouter, HTTPException
from app.models.request import GraphQueryRequest

router = APIRouter()


@router.post("/api/v1/graph/query")
async def graph_query(req: GraphQueryRequest):
    raise HTTPException(status_code=501, detail="NL2Cypher graph query will be available in v0.2")
