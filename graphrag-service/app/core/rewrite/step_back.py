from langchain_core.messages import HumanMessage
from app.core.rewrite.base import BaseRewriter


class StepBackRewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        from app.core.llm import get_llm

        prompt = f"""你是查询抽象专家。请将以下具体问题抽象为一个更高层次的一般性问题，
以便检索到更广泛的背景知识。

具体问题: {query}

请输出抽象后的问题，不要解释。"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        step_back_query = result.content.strip()

        return [query, step_back_query]
