from pydantic import BaseModel, Field


class OrchestrateRequest(BaseModel):
    query: str = Field(..., description="用户查询", min_length=1)
    session_id: str | None = Field(None, description="会话ID，不传则新建")
    top_k: int = Field(5, description="返回结果数量", ge=1, le=20)
    enable_graph: bool = Field(True, description="是否启用图谱检索")
    project_id: str = Field("default", description="项目ID")
    template_name: str = Field("it_ops", description="行业模板名称")


class GraphQueryRequest(BaseModel):
    query: str = Field(..., description="自然语言查询")
    project_id: str = Field("default", description="项目ID")


class IntentClassifyRequest(BaseModel):
    query: str = Field(..., description="待分类的查询")
