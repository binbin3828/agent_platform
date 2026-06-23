from langchain_core.messages import HumanMessage
from app.core.rewrite.base import BaseRewriter
from app.config.settings import settings


class MultiQueryRewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        from app.core.llm import get_llm

        num = settings.rewrite_multi_query_num
        prompt = f"""你是查询改写专家。请将以下问题改写成{num}个不同角度的问题，
以获取更全面的检索结果。每个问题一行，不要编号。

原始问题: {query}"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])

        queries = [q.strip() for q in result.content.strip().split("\n") if q.strip()]
        queries.insert(0, query)
        return queries
