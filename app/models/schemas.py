from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    status: str = "indexed"


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    file_type: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    doc_id: str
    status: str = "deleted"
    chunks_removed: int


class Source(BaseModel):
    document: str
    doc_id: str
    chunk_text: str
    score: float
    chunk_index: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    provider: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    provider_used: str


class HealthResponse(BaseModel):
    status: str
    providers: dict[str, bool]
    vector_store: str


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
