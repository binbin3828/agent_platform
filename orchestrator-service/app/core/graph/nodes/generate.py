from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


async def generate_node(state: OrchestrateState) -> dict:
    docs = state.get("retrieved_documents", [])
    docs_text = "\n\n".join(
        f"【来源:{d['source']}】{d['content']}" for d in docs[:5]
    ) if docs else "未检索到相关文档"

    history = state.get("messages", [])[-6:]

    system_prompt = f"""你是企业智能助手。请根据检索到的信息回答用户问题。

要求:
1. 仅基于检索到的信息回答，不要编造
2. 如果信息不足，明确说明
3. 引用来源

检索信息:
{docs_text}

图谱上下文:
{state.get('graph_context', '无')}"""

    messages = [SystemMessage(content=system_prompt)]
    for msg in history:
        messages.append(msg)
    messages.append(HumanMessage(content=state.get("completed_query", state["query"])))

    llm = get_llm()
    result = await llm.ainvoke(messages)

    sources = [
        {"doc_id": d.get("doc_id", ""), "source": d.get("source", ""),
         "score": d.get("rerank_score", d.get("score", 0))}
        for d in docs[:5]
    ]

    return {
        "answer": result.content,
        "sources": sources,
        "confidence": state.get("sufficiency_score", 0.5),
        "messages": [AIMessage(content=result.content)],
    }
