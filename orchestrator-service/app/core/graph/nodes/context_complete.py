from langchain_core.messages import HumanMessage
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


async def context_complete_node(state: OrchestrateState) -> dict:
    entities = state.get("entities", [])
    entities_str = ", ".join(f"{e['name']}({e['type']})" for e in entities) if entities else "无"

    messages = state.get("messages", [])
    recent = messages[-4:] if len(messages) >= 4 else messages
    history_str = "\n".join(str(m) for m in recent) if recent else "无历史对话"

    prompt = f"""你是上下文补全专家。用户的问题可能省略了上下文，请根据以下信息补全查询。

已知实体: {entities_str}
对话历史: {history_str}
原始问题: {state['query']}

请输出补全后的完整查询，不要解释。"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    return {"completed_query": result.content.strip()}
