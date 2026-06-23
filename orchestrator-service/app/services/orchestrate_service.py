import uuid
import redis.asyncio as redis
from langgraph.checkpoint.redis import RedisSaver
from langchain_core.messages import HumanMessage

from app.core.graph.builder import build_graph
from app.core.graph.states import OrchestrateState
from app.core.agents.registry import AgentRegistry
from app.config.settings import settings


class OrchestrateService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._graph = None
        self._checkpointer = None

    async def _get_graph(self):
        if self._graph is None:
            redis_url = f"redis://{settings.redis_host}:{settings.redis_port}/{settings.redis_db}"
            self._checkpointer = RedisSaver(redis_url=redis_url)
            self._graph = build_graph(enable_handoff=settings.handoff_enabled).compile(
                checkpointer=self._checkpointer
            )
        return self._graph

    async def run(self, query: str, session_id: str | None = None,
                  top_k: int = 5, enable_graph: bool = True,
                  project_id: str = "default", template_name: str = "it_ops") -> dict:
        if not session_id:
            session_id = str(uuid.uuid4())

        config = {"configurable": {"thread_id": session_id}}

        initial_state: OrchestrateState = {
            "query": query,
            "session_id": session_id,
            "project_id": project_id,
            "template_name": template_name,
            "entities": [],
            "completed_query": "",
            "intent": "",
            "rewrite_strategy": "auto",
            "retrieved_documents": [],
            "graph_context": "",
            "sufficiency_score": 0.0,
            "sufficiency_reason": "",
            "is_sufficient": False,
            "reflection_round": 0,
            "rewritten_query": "",
            "current_agent": "coordinator",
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
            "messages": [HumanMessage(content=query)],
            "error": "",
        }

        graph = await self._get_graph()
        result = await graph.ainvoke(initial_state, config=config)
        return result
