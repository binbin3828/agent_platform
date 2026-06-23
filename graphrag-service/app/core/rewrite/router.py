from app.core.rewrite.hyde import HyDERewriter
from app.core.rewrite.multi_query import MultiQueryRewriter
from app.core.rewrite.step_back import StepBackRewriter

STRATEGY_MAP = {
    "hyde": HyDERewriter,
    "multi_query": MultiQueryRewriter,
    "step_back": StepBackRewriter,
    "none": None,
    "auto": None,
}

INTENT_STRATEGY_MAP = {
    "factual_query": "hyde",
    "analytical_query": "multi_query",
    "broad_exploration": "step_back",
    "graph_navigation": "none",
    "casual_chat": "none",
}


class RewriteRouter:
    def get_strategy(self, intent: str = "", explicit_strategy: str = "auto") -> str:
        if explicit_strategy and explicit_strategy != "auto":
            return explicit_strategy
        return INTENT_STRATEGY_MAP.get(intent, "multi_query")

    async def rewrite(self, query: str, strategy: str) -> list[str]:
        if strategy == "none":
            return [query]

        rewriter_class = STRATEGY_MAP.get(strategy)
        if not rewriter_class:
            return [query]

        rewriter = rewriter_class()
        return await rewriter.rewrite(query)
