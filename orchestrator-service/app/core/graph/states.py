from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage


def reducer_messages(old: list, new: list) -> list:
    return (old or []) + (new or [])


def reducer_list(old: list, new: list) -> list:
    return (old or []) + (new or [])


class OrchestrateState(TypedDict):
    # 输入
    query: str
    session_id: str
    project_id: str
    template_name: str

    # NER阶段
    entities: list[dict]

    # 上下文补全阶段
    completed_query: str

    # 意图分类阶段
    intent: str
    rewrite_strategy: str

    # 检索阶段
    retrieved_documents: list[dict]
    graph_context: str

    # 充分性评估阶段
    sufficiency_score: float
    sufficiency_reason: str
    is_sufficient: bool

    # 反思阶段
    reflection_round: int
    rewritten_query: str

    # 生成阶段
    answer: str
    sources: list[dict]
    confidence: float

    # 幻觉抑制
    fact_check_result: dict | None
    needs_regeneration: bool

    # v0.2+ 预留
    current_agent: str
    handoff_message: dict | None
    agent_findings: Annotated[list[dict], reducer_list]
    handoff_depth: int
    handoff_history: list[str]

    # LLM预算
    llm_call_count: int
    llm_token_count: int

    # 对话历史
    messages: Annotated[list[BaseMessage], reducer_messages]

    # 错误
    error: str
