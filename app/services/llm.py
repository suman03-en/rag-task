import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import errors, types

from app.schemas.chat import (
    BookingToolArgs,
    ChatMessage,
    QueryRoutingResult,
    SourceChunk,
)


@dataclass(frozen=True)
class RAGModelOutput:
    """Output from the Respond / Book generation step."""

    text: str | None = None
    tool_call: BookingToolArgs | None = None


class LLMProvider(Protocol):
    """Protocol for LLM chat, routing, tool-calling, and embedding operations."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts into float vectors."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query into a float vector."""
        ...

    async def contextualize_and_route(
        self,
        history: list[ChatMessage],
        user_message: str,
        available_filenames: list[str],
    ) -> QueryRoutingResult:
        """Rewrite follow-ups, detect Document filename hints, and decide retrieval."""
        ...

    async def generate_rag_response(
        self,
        history: list[ChatMessage],
        user_message: str,
        context_chunks: list[SourceChunk],
        current_datetime_iso: str,
    ) -> RAGModelOutput:
        """Generate an answer from retrieved Chunks or invoke book_interview."""
        ...

    async def generate_tool_followup(
        self,
        history: list[ChatMessage],
        user_message: str,
        tool_result_message: str,
    ) -> str:
        """Produce a natural user-facing reply after executing or rejecting a booking."""
        ...


_BOOK_INTERVIEW_DECLARATION = types.FunctionDeclaration(
    name="book_interview",
    description=(
        "Book an interview once the user has provided all four required fields: "
        "name, email, date (YYYY-MM-DD), and time (HH:MM in 24-hour format). "
        "Do NOT call this tool if any field is missing or ambiguous; ask the user instead."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "name": types.Schema(type=types.Type.STRING, description="Candidate full name."),
            "email": types.Schema(type=types.Type.STRING, description="Candidate email address."),
            "date": types.Schema(
                type=types.Type.STRING,
                description="Interview date in YYYY-MM-DD format.",
            ),
            "time": types.Schema(
                type=types.Type.STRING,
                description="Interview time in HH:MM 24-hour format.",
            ),
        },
        required=["name", "email", "date", "time"],
    ),
)


_EMBED_BATCH_SIZE = 100
_RETRY_DELAY_RE = re.compile(r"retry(?: in|Delay['\":\s]+)\s*([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def _extract_retry_delay_seconds(exc: errors.ClientError, default: float = 30.0) -> float:
    """Extract server-suggested retry delay in seconds from a 429 ClientError."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return default


class GeminiProvider:
    """Google Gemini implementation of LLMProvider using the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        llm_model: str = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
        embedding_fallback_model: str | None = "gemini-embedding-2",
        max_embed_retries: int = 3,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._embedding_fallback_model = embedding_fallback_model
        self._max_embed_retries = max_embed_retries
        self._sleep_fn = sleep_fn

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            vectors = await self._embed_batch_with_retry(batch)
            all_vectors.extend(vectors)
        return all_vectors

    async def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        active_model = self._embedding_model
        fallback_used = False

        for attempt in range(self._max_embed_retries + 1):
            try:
                response = await self._client.aio.models.embed_content(
                    model=active_model,
                    contents=batch,
                )
                embeddings = response.embeddings or []
                return [list(item.values or []) for item in embeddings]
            except errors.ClientError as exc:
                if exc.code != 429:
                    raise
                if (
                    not fallback_used
                    and self._embedding_fallback_model
                    and self._embedding_fallback_model != active_model
                ):
                    active_model = self._embedding_fallback_model
                    fallback_used = True
                    continue
                if attempt >= self._max_embed_retries:
                    raise
                delay = _extract_retry_delay_seconds(exc)
                await self._sleep_fn(delay)
        return []

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_texts([text])
        return vectors[0] if vectors else []

    async def contextualize_and_route(
        self,
        history: list[ChatMessage],
        user_message: str,
        available_filenames: list[str],
    ) -> QueryRoutingResult:
        history_text = _format_history(history)
        files_text = ", ".join(available_filenames) if available_filenames else "(none)"
        prompt = (
            "Given the conversation history, available document filenames, and the latest "
            "user message:\n"
            "1. Rewrite the latest user message into a standalone search query.\n"
            "2. Extract any document filenames or title keywords the user explicitly targets "
            "into `document_hints` (empty list if querying generally).\n"
            "3. Set `needs_retrieval` to false ONLY for pure greetings or pure interview "
            "booking turns that do not ask about document content.\n\n"
            f"Available filenames: {files_text}\n"
            f"Conversation history:\n{history_text}\n"
            f"Latest user message: {user_message}"
        )
        response = await self._client.aio.models.generate_content(
            model=self._llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QueryRoutingResult,
                temperature=0.0,
            ),
        )
        raw_text = response.text or "{}"
        return QueryRoutingResult.model_validate_json(raw_text)

    async def generate_rag_response(
        self,
        history: list[ChatMessage],
        user_message: str,
        context_chunks: list[SourceChunk],
        current_datetime_iso: str,
    ) -> RAGModelOutput:
        context_block = _format_context_chunks(context_chunks)
        system_instruction = (
            "You are a helpful AI assistant for Palm Mind AI. "
            f"Current date and time: {current_datetime_iso}.\n"
            "Answer questions using ONLY the provided document context when relevant. "
            "If the context does not contain the answer, say so clearly.\n"
            "If the user wants to book an interview, collect their name, email, date "
            "(YYYY-MM-DD), and time (HH:MM 24h) across turns. Only call `book_interview` "
            "when all four fields are known."
        )
        contents = _build_contents(history, user_message, context_block)
        response = await self._client.aio.models.generate_content(
            model=self._llm_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(function_declarations=[_BOOK_INTERVIEW_DECLARATION])],
                temperature=0.2,
            ),
        )

        if response.function_calls:
            call = response.function_calls[0]
            if call.name == "book_interview" and call.args:
                return RAGModelOutput(
                    tool_call=BookingToolArgs.model_validate(dict(call.args))
                )

        return RAGModelOutput(text=response.text or "")

    async def generate_tool_followup(
        self,
        history: list[ChatMessage],
        user_message: str,
        tool_result_message: str,
    ) -> str:
        history_text = _format_history(history)
        prompt = (
            f"Conversation history:\n{history_text}\n"
            f"User message: {user_message}\n"
            f"Booking tool outcome: {tool_result_message}\n\n"
            "Write a concise, helpful response to the user reflecting this outcome."
        )
        response = await self._client.aio.models.generate_content(
            model=self._llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return response.text or tool_result_message


def _format_history(history: list[ChatMessage]) -> str:
    if not history:
        return "(no prior messages)"
    return "\n".join(f"{msg.role}: {msg.content}" for msg in history)


def _format_context_chunks(chunks: list[SourceChunk]) -> str:
    if not chunks:
        return "(no document context retrieved)"
    lines = [
        f"[{chunk.filename} | chunk {chunk.chunk_index} | score {chunk.score:.3f}]\n{chunk.text}"
        for chunk in chunks
    ]
    return "\n\n---\n\n".join(lines)


def _build_contents(
    history: list[ChatMessage],
    user_message: str,
    context_block: str,
) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in history:
        role = "model" if msg.role == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=msg.content)])
        )
    augmented_user = (
        f"Retrieved Context:\n{context_block}\n\nUser Question / Request:\n{user_message}"
    )
    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=augmented_user)])
    )
    return contents
