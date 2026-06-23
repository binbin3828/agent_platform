from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.models.request import OrchestrateRequest
from app.models.response import OrchestrateResponse, StreamEvent
from app.services.orchestrate_service import OrchestrateService

router = APIRouter()


@router.post("/api/v1/orchestrate")
async def orchestrate(req: OrchestrateRequest):
    try:
        service = OrchestrateService()
        result = await service.run(
            query=req.query,
            session_id=req.session_id,
            top_k=req.top_k,
            enable_graph=req.enable_graph,
            project_id=req.project_id,
            template_name=req.template_name,
        )

        if result.get("error"):
            raise HTTPException(status_code=500, detail=result["error"])

        sources = [
            {"doc_id": s.get("doc_id", ""), "content": "", "source": s.get("source", ""), "score": s.get("score", 0)}
            for s in result.get("sources", [])
        ]

        return {
            "code": 0,
            "message": "success",
            "data": {
                "answer": result.get("answer", ""),
                "sources": sources,
                "confidence": result.get("confidence", 0.0),
                "trace_id": result.get("session_id", ""),
                "session_id": result.get("session_id", ""),
            },
            "trace_id": result.get("session_id", ""),
            "timestamp": "",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
