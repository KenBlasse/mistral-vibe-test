from pydantic import BaseModel
from typing import Optional, List


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = "mistral-tiny"  # Default für Mistral API
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048


class RAGChatRequest(BaseModel):
    query: str
    model: Optional[str] = "mistral-7b"  # Lokales Modell
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    top_k: Optional[int] = 3  # Anzahl der Retrieval-Ergebnisse


class DocumentUploadRequest(BaseModel):
    file_path: str  # Pfad zur hochgeladenen Datei
    document_name: Optional[str] = None


class RAGResponse(BaseModel):
    answer: str
    retrieved_chunks: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    local_models: Optional[List[str]] = None
