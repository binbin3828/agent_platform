from typing import Literal
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


class IntentResult(BaseModel):
    intent: str = Field(description="意图分类")
    rewrite_strategy: Literal["hyde", "multi_query", "step_back", "auto", "none"] = Field(
        default="auto", description="推荐的改写策略"
    )


intent_parser = PydanticOutputParser(pydantic_object=IntentResult)


async def intent_classify_node(state: OrchestrateState) -> dict:
    prompt = f"""你是意图分类专家。根据用户查询判断意图类型和推荐改写策略。

分类规则:
- factual_query: 查询具体事实，需要精确匹配 → hyde
- analytical_query: 需要多角度分析 → multi_query
- broad_exploration: 宽泛问题，需要抽象到更高层 → step_back
- graph_navigation: 查询实体关系 → auto
- casual_chat: 闲聊，不需要检索 → none

{intent_parser.get_format_instructions()}

用户查询: {state.get('completed_query', state['query'])}"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    try:
        parsed = intent_parser.parse(result.content)
        intent = parsed.intent
        strategy = parsed.rewrite_strategy
    except Exception:
        intent = "analytical_query"
        strategy = "multi_query"

    return {
        "intent": intent,
        "rewrite_strategy": strategy,
    }
