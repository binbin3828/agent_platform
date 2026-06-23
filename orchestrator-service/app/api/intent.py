from fastapi import APIRouter, HTTPException
from app.models.request import IntentClassifyRequest

router = APIRouter()


@router.post("/api/v1/intent/classify")
async def classify_intent(req: IntentClassifyRequest):
    from app.core.graph.nodes.intent_classify import intent_classify_node
    from app.core.graph.states import OrchestrateState

    state: OrchestrateState = {
        "query": req.query,
        "session_id": "",
        "project_id": "",
        "template_name": "",
        "entities": [],
        "completed_query": req.query,
        "intent": "",
        "rewrite_strategy": "",
        "retrieved_documents": [],
        "graph_context": "",
        "sufficiency_score": 0.0,
        "sufficiency_reason": "",
        "is_sufficient": False,
        "reflection_round": 0,
        "rewritten_query": "",
        "current_agent": "",
        "handoff_message": None,
        "agent_findings": [],
        "handoff_depth": 0,
        "handoff_history": [],
        "answer": "",
        "sources": [],
        "confidence": 0.0,
        "fact_check_result": None,
        "needs_regeneration": False,
        "llm_call_count": 0,
        "llm_token_count": 0,
        "messages": [],
        "error": "",
    }

    result = await intent_classify_node(state)
    return {
        "code": 0,
        "data": {
            "intent": result.get("intent", ""),
            "rewrite_strategy": result.get("rewrite_strategy", ""),
        },
    }
