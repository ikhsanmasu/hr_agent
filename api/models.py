# Pydantic model untuk request/response API
from pydantic import BaseModel


class Source(BaseModel):
    filename: str
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    tool_used: bool = False


class UploadResponse(BaseModel):
    filename: str
    total_chunks: int
    message: str
