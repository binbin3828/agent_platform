from app.core.graph.states import OrchestrateState
from app.config.settings import settings


def route_after_sufficiency(state: OrchestrateState) -> str:
    if state.get("is_sufficient", False):
        return "generate"
    if state.get("reflection_round", 0) >= settings.max_reflection_rounds:
        return "force_generate"
    return "rewrite"


def route_after_fact_check(state: OrchestrateState) -> str:
    if state.get("needs_regeneration", False):
        return "regenerate"
    return "pass"


def route_after_handoff(state: OrchestrateState) -> str:
    """v0.2: Handoff 路由"""
    if state.get("handoff_message") is not None:
        return "handoff"
    return "fact_check"
