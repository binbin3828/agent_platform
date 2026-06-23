from langchain_core.messages import HumanMessage
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


async def rewrite_query_node(state: OrchestrateState) -> dict:
    new_round = state.get("reflection_round", 0) + 1

    prompt = f"""你是查询改写专家。之前的检索结果不够充分，请改写查询以获得更好的检索结果。

原始查询: {state.get('completed_query', state['query'])}
上次查询: {state.get('rewritten_query', state.get('completed_query', state['query']))}
不充分原因: {state.get('sufficiency_reason', '未知')}
已尝试轮次: {new_round}

请输出改写后的查询，换一个角度或更具体，不要解释。"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    return {
        "reflection_round": new_round,
        "rewritten_query": result.content.strip(),
    }
