from typing import Any, Optional

from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    top_k: Optional[int] = None


class SourceChunk(BaseModel):
    source: str
    page: Optional[int] = None
    snippet: str


class AgentStep(BaseModel):
    tool: Optional[str] = None
    input: Any = None
    observation_preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    session_id: str
    steps: list[AgentStep] = []


class IngestRequest(BaseModel):
    pdf_dir: Optional[str] = None


class IngestResponse(BaseModel):
    files_processed: int
    chunks_created: int
    vector_store_path: str


class HealthResponse(BaseModel):
    status: str
    vector_store_loaded: bool
