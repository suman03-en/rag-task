from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ChunkingStrategy(StrEnum):
    """Supported text chunking strategies for Document ingestion."""

    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class DocumentResponse(BaseModel):
    """Public metadata representation of an ingested Document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int
    uploaded_at: datetime


class IngestResponse(BaseModel):
    """Response returned after ingesting a Document."""

    document: DocumentResponse
    message: str = Field(default="Document ingested successfully.")
