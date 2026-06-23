from pydantic import BaseModel


class Source(BaseModel):
    doc_id: str
    content: str
    source: str
    score: float


class OrchestrateResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float
    trace_id: str
    session_id: str


class StreamEvent(BaseModel):
    type: str
    step: str = ""
    msg: str = ""
    text: str = ""
    code: int = 0
    message: str = ""
