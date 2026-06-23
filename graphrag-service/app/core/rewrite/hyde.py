from langchain_core.messages import HumanMessage
from app.core.rewrite.base import BaseRewriter


class HyDERewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        from app.core.llm import get_llm

        prompt = f"""请针对以下问题给出一个详细的专业回答。
不需要完全正确，但要包含相关专业术语和概念。

问题: {query}"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        hypothetical_answer = result.content.strip()

        return [query, hypothetical_answer]
