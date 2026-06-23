from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from app.core.graph.states import OrchestrateState
from app.core.llm import get_llm


class Entity(BaseModel):
    name: str = Field(description="实体名称")
    type: str = Field(description="实体类型")


class NERResult(BaseModel):
    entities: list[Entity] = Field(default_factory=list, description="识别出的实体列表")


ner_parser = PydanticOutputParser(pydantic_object=NERResult)

# 默认实体类型（MVP 硬编码，v0.2 从模板加载）
DEFAULT_ENTITY_TYPES = "service(微服务), database(数据库), person(人员), department(部门), concept(概念)"


async def ner_node(state: OrchestrateState) -> dict:
    prompt = f"""你是NER实体识别专家。从用户问题中提取所有关键实体。

实体类型: {DEFAULT_ENTITY_TYPES}

{ner_parser.get_format_instructions()}

用户问题: {state['query']}"""

    llm = get_llm()
    result = await llm.ainvoke([HumanMessage(content=prompt)])

    try:
        parsed = ner_parser.parse(result.content)
        entities = [e.model_dump() for e in parsed.entities]
    except Exception:
        entities = []

    return {"entities": entities}
