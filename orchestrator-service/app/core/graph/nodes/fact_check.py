import json
import re
from langchain_core.messages import HumanMessage
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


async def fact_check_node(state: OrchestrateState) -> dict:
    answer = state.get("answer", "")
    docs = state.get("retrieved_documents", [])

    # 第一层: 规则校验
    rule_result = _rule_based_check(answer, docs)

    # 第二层: LLM校验
    if not rule_result["is_consistent"]:
        llm_result = await _llm_check(answer, docs)
    else:
        llm_result = {"is_consistent": True, "hallucinated_parts": []}

    is_consistent = rule_result["is_consistent"] and llm_result["is_consistent"]
    hallucinated = rule_result.get("hallucinated_parts", []) + llm_result.get("hallucinated_parts", [])

    return {
        "fact_check_result": {
            "is_consistent": is_consistent,
            "hallucinated_parts": hallucinated,
            "needs_regeneration": not is_consistent and len(hallucinated) > 0,
        },
        "needs_regeneration": not is_consistent and len(hallucinated) > 0,
    }


def _rule_based_check(answer: str, docs: list[dict]) -> dict:
    hallucinated = []
    numbers = re.findall(r'\b\d+\.?\d*\b', answer)
    for num in numbers:
        try:
            val = float(num)
            if val > 1:
                found = any(num in d["content"] for d in docs)
                if not found:
                    hallucinated.append(f"数字'{num}'无检索依据")
        except ValueError:
            continue
    return {
        "is_consistent": len(hallucinated) == 0,
        "hallucinated_parts": hallucinated,
    }


async def _llm_check(answer: str, docs: list[dict]) -> dict:
    docs_text = "\n".join(d["content"] for d in docs[:5]) if docs else "无检索结果"

    prompt = f"""你是事实一致性校验专家。检查回答是否有检索依据。

规则:
1. 回答中的每个断言必须在检索信息中有依据
2. 无依据的内容标记为"幻觉"
3. 如果存在幻觉，标记needs_regeneration=true

检索信息:
{docs_text}

回答:
{answer}

请输出JSON:
{{"is_consistent": true/false, "hallucinated_parts": ["无依据的内容1"], "needs_regeneration": true/false}}"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    try:
        check = json.loads(result.content)
    except (json.JSONDecodeError, Exception):
        check = {"is_consistent": True, "hallucinated_parts": [], "needs_regeneration": False}

    return check
