"""v0.2: Handoff 节点实现（MVP 为桩）"""

from app.core.graph.states import OrchestrateState


async def handoff_decision_node(state: OrchestrateState) -> dict:
    return {"handoff_message": None}


async def agent_execute_node(state: OrchestrateState) -> dict:
    return {}
