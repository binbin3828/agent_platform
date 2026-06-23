from app.core.graph.states import OrchestrateState
from app.core.graph.nodes.generate import generate_node


async def force_generate_node(state: OrchestrateState) -> dict:
    return await generate_node(state)
