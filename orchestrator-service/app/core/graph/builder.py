from langgraph.graph import StateGraph, START, END
from app.core.graph.states import OrchestrateState
from app.core.graph.nodes.ner import ner_node
from app.core.graph.nodes.context_complete import context_complete_node
from app.core.graph.nodes.intent_classify import intent_classify_node
from app.core.graph.nodes.retrieve import retrieve_node
from app.core.graph.nodes.sufficiency import sufficiency_node
from app.core.graph.nodes.rewrite_query import rewrite_query_node
from app.core.graph.nodes.generate import generate_node
from app.core.graph.nodes.fact_check import fact_check_node
from app.core.graph.nodes.force_generate import force_generate_node
from app.core.graph.edges import (
    route_after_sufficiency,
    route_after_fact_check,
)


def build_graph(enable_handoff: bool = False) -> StateGraph:
    graph = StateGraph(OrchestrateState)

    # 核心节点
    graph.add_node("ner", ner_node)
    graph.add_node("context_complete", context_complete_node)
    graph.add_node("intent_classify", intent_classify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("sufficiency", sufficiency_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("fact_check", fact_check_node)
    graph.add_node("force_generate", force_generate_node)

    # 固定边: 主流程
    graph.add_edge(START, "ner")
    graph.add_edge("ner", "context_complete")
    graph.add_edge("context_complete", "intent_classify")
    graph.add_edge("intent_classify", "retrieve")
    graph.add_edge("retrieve", "sufficiency")

    # 条件边: 充分性评估后
    graph.add_conditional_edges("sufficiency", route_after_sufficiency, {
        "generate": "generate",
        "rewrite": "rewrite_query",
        "force_generate": "force_generate",
    })

    # 改写后回到检索
    graph.add_edge("rewrite_query", "retrieve")

    # v0.2: Handoff 节点注入点
    if enable_handoff:
        from app.core.graph.nodes.handoff import handoff_decision_node, agent_execute_node
        from app.core.graph.edges import route_after_handoff
        graph.add_node("handoff_decision", handoff_decision_node)
        graph.add_node("agent_execute", agent_execute_node)
        graph.add_conditional_edges("generate", route_after_handoff, {
            "handoff": "handoff_decision",
            "fact_check": "fact_check",
        })
        graph.add_edge("handoff_decision", "agent_execute")
        graph.add_edge("agent_execute", "sufficiency")
    else:
        graph.add_edge("generate", "fact_check")

    # 强制生成后走事实校验
    graph.add_edge("force_generate", "fact_check")

    # 条件边: 事实校验后
    graph.add_conditional_edges("fact_check", route_after_fact_check, {
        "pass": END,
        "regenerate": "generate",
    })

    return graph
