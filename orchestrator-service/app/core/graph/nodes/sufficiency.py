from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


class SufficiencyResult(BaseModel):
    score: float = Field(description="充分性分数0-1", ge=0, le=1)
    reason: str = Field(description="评估理由")
    is_sufficient: bool = Field(description="是否充分")
    missing_aspects: list[str] = Field(default_factory=list, description="缺失的方面")


sufficiency_parser = PydanticOutputParser(pydantic_object=SufficiencyResult)


async def sufficiency_node(state: OrchestrateState) -> dict:
    docs = state.get("retrieved_documents", [])
    if not docs:
        return {
            "sufficiency_score": 0.0,
            "sufficiency_reason": "检索结果为空",
            "is_sufficient": False,
        }

    docs_summary = "\n".join(
        f"[{d['source']}] {d['content'][:200]}" for d in docs[:5]
    )

    prompt = f"""你是信息充分性评估专家。评估检索结果是否足以回答用户问题。

评估标准:
1. 信息是否直接相关
2. 是否覆盖了问题的所有方面
3. 信息是否具体而非泛泛而谈

{sufficiency_parser.get_format_instructions()}

用户问题: {state.get('completed_query', state['query'])}
检索结果:
{docs_summary}
图谱上下文:
{state.get('graph_context', '无')}"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    try:
        parsed = sufficiency_parser.parse(result.content)
    except Exception:
        parsed = SufficiencyResult(score=0.5, reason="评估异常", is_sufficient=True, missing_aspects=[])

    return {
        "sufficiency_score": parsed.score,
        "sufficiency_reason": parsed.reason,
        "is_sufficient": parsed.is_sufficient,
    }
