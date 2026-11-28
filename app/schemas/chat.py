from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class ChatMessage(BaseModel):
    """Single turn stored in Redis Session memory."""

    role: Literal["user", "assistant"]
    content: str


class QueryRoutingResult(BaseModel):
    """Structured output from the Contextualize & Route stage."""

    standalone_query: str = Field(
        description="User query rewritten to be self-contained using conversation history."
    )
    document_hints: list[str] = Field(
        default_factory=list,
        description="Document filenames or title keywords explicitly referenced by the user.",
    )
    needs_retrieval: bool = Field(
        default=True,
        description="Whether answering requires searching ingested Documents.",
    )


class SourceChunk(BaseModel):
    """Retrieved Chunk summary returned with a RAG response."""

    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class BookingToolArgs(BaseModel):
    """Arguments extracted by the LLM for the book_interview tool."""

    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=254)
    date: str = Field(description="Interview date in YYYY-MM-DD format.")
    time: str = Field(description="Interview time in HH:MM 24-hour format.")


class BookingCreate(BaseModel):
    """Validated interview Booking payload."""

    session_id: str
    name: str = Field(min_length=1, max_length=200)
    email: EmailStr
    date: date
    time: time


class BookingResponse(BaseModel):
    """Persisted interview Booking returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    name: str
    email: EmailStr
    date: date
    time: time
    created_at: datetime


class ChatRequest(BaseModel):
    """Request payload for the Conversational RAG API."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "message": "What skills are listed in resume.pdf?",
                }
            ]
        }
    )

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional Session ID. Omit on the first turn to auto-generate one.",
    )
    message: str = Field(min_length=1, max_length=8000)
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional explicit Document IDs to restrict retrieval.",
    )


class ChatResponse(BaseModel):
    """Response payload from the Conversational RAG API."""

    session_id: str
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)
    booking: BookingResponse | None = None
