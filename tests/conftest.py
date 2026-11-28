import math
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.schemas.chat import (
    BookingToolArgs,
    ChatMessage,
    QueryRoutingResult,
    SourceChunk,
)
from app.services.llm import RAGModelOutput
from app.services.vector_store import ChunkRecord


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


class FakeLLMProvider:
    """Deterministic in-memory LLM & embedding provider for testing."""

    def __init__(self) -> None:
        self.last_routing_history: list[ChatMessage] = []
        self.last_standalone_query: str = ""
        self.next_tool_call: BookingToolArgs | None = None
        self.next_answer: str | None = None

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "python" in lower or "fastapi" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "interview" in lower or "policy" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]

    async def contextualize_and_route(
        self,
        history: list[ChatMessage],
        user_message: str,
        available_filenames: list[str],
    ) -> QueryRoutingResult:
        self.last_routing_history = list(history)
        hints = [name for name in available_filenames if name.lower() in user_message.lower()]
        standalone = user_message
        if history and "that" in user_message.lower():
            standalone = f"{history[-2].content} -> {user_message}"
        self.last_standalone_query = standalone
        needs_retrieval = "book" not in user_message.lower()
        return QueryRoutingResult(
            standalone_query=standalone,
            document_hints=hints,
            needs_retrieval=needs_retrieval,
        )

    async def generate_rag_response(
        self,
        history: list[ChatMessage],
        user_message: str,
        context_chunks: list[SourceChunk],
        current_datetime_iso: str,
    ) -> RAGModelOutput:
        if self.next_tool_call is not None:
            call = self.next_tool_call
            self.next_tool_call = None
            return RAGModelOutput(tool_call=call)
        if self.next_answer is not None:
            ans = self.next_answer
            self.next_answer = None
            return RAGModelOutput(text=ans)
        if context_chunks:
            summary = " | ".join(f"{c.filename}: {c.text}" for c in context_chunks)
            return RAGModelOutput(text=f"Based on documents: {summary}")
        return RAGModelOutput(text="Please provide any missing details.")

    async def generate_tool_followup(
        self,
        history: list[ChatMessage],
        user_message: str,
        tool_result_message: str,
    ) -> str:
        return tool_result_message


class InMemoryVectorStore:
    """In-memory VectorStore mimicking Qdrant filtering and cosine scoring."""

    def __init__(self) -> None:
        self.records: list[ChunkRecord] = []

    async def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        self.records.extend(chunks)

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[SourceChunk]:
        candidates = self.records
        if document_ids:
            allowed = set(document_ids)
            candidates = [r for r in candidates if r.document_id in allowed]
        scored = [
            SourceChunk(
                document_id=r.document_id,
                filename=r.filename,
                chunk_index=r.chunk_index,
                score=_cosine(query_vector, r.vector),
                text=r.text,
            )
            for r in candidates
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


class InMemorySessionMemory:
    """In-memory SessionMemory mimicking Redis list storage."""

    def __init__(self) -> None:
        self.sessions: dict[str, list[ChatMessage]] = {}

    async def get_history(self, session_id: str, limit: int) -> list[ChatMessage]:
        items = self.sessions.get(session_id, [])
        return items[-limit:] if limit > 0 else list(items)

    async def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        history = self.sessions.setdefault(session_id, [])
        history.append(ChatMessage(role="user", content=user_message))
        history.append(ChatMessage(role="assistant", content=assistant_message))


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_vector_store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def fake_memory() -> InMemorySessionMemory:
    return InMemorySessionMemory()


@pytest.fixture
async def test_app(
    tmp_path: Path,
    fake_llm: FakeLLMProvider,
    fake_vector_store: InMemoryVectorStore,
    fake_memory: InMemorySessionMemory,
) -> AsyncGenerator[FastAPI, None]:
    db_file = tmp_path / "test.db"
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        gemini_api_key="test-key",
    )
    app = create_app(
        settings=settings,
        llm_override=fake_llm,
        vector_store_override=fake_vector_store,
        memory_override=fake_memory,
    )
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(test_app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
