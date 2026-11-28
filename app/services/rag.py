import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentRecord
from app.schemas.chat import BookingResponse, ChatRequest, ChatResponse, SourceChunk
from app.services.booking import BookingService, BookingValidationError
from app.services.llm import LLMProvider
from app.services.memory import SessionMemory
from app.services.vector_store import VectorStore


class ConversationalRAGService:
    """Custom 3-stage conversational RAG pipeline with Redis memory and booking tool."""

    def __init__(
        self,
        llm: LLMProvider,
        vector_store: VectorStore,
        memory: SessionMemory,
        booking_service: BookingService,
        history_window: int = 20,
        top_k: int = 5,
    ) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._memory = memory
        self._booking_service = booking_service
        self._history_window = history_window
        self._top_k = top_k

    async def handle_chat(
        self,
        db: AsyncSession,
        request: ChatRequest,
        now: datetime | None = None,
    ) -> ChatResponse:
        """Execute Contextualize & Route -> Retrieve -> Respond / Book."""
        session_id = request.session_id or str(uuid.uuid4())
        history = await self._memory.get_history(
            session_id=session_id,
            limit=self._history_window,
        )
        docs_stmt = select(DocumentRecord).order_by(DocumentRecord.uploaded_at.desc())
        documents = list((await db.execute(docs_stmt)).scalars().all())
        available_filenames = list(dict.fromkeys(doc.filename for doc in documents))

        # Stage 1: Contextualize & Route
        routing = await self._llm.contextualize_and_route(
            history=history,
            user_message=request.message,
            available_filenames=available_filenames,
        )

        # Stage 2: Retrieve
        sources: list[SourceChunk] = []
        if routing.needs_retrieval and documents:
            target_doc_ids = _resolve_target_document_ids(
                explicit_ids=request.document_ids,
                hints=routing.document_hints,
                documents=documents,
            )
            query_vector = await self._llm.embed_query(routing.standalone_query)
            sources = await self._vector_store.search(
                query_vector=query_vector,
                top_k=self._top_k,
                document_ids=target_doc_ids,
            )

        # Stage 3: Respond / Book
        current_dt = (now or datetime.now()).isoformat(timespec="minutes")
        model_output = await self._llm.generate_rag_response(
            history=history,
            user_message=request.message,
            context_chunks=sources,
            current_datetime_iso=current_dt,
        )

        booking: BookingResponse | None = None
        if model_output.tool_call is not None:
            try:
                booking = await self._booking_service.create_booking(
                    db=db,
                    session_id=session_id,
                    args=model_output.tool_call,
                    now=now,
                )
                tool_msg = (
                    f"Booking confirmed (ID: {booking.id}) for {booking.name} "
                    f"({booking.email}) on {booking.date.isoformat()} at "
                    f"{booking.time.strftime('%H:%M')}."
                )
            except BookingValidationError as exc:
                tool_msg = f"Booking validation failed: {exc}"

            answer = await self._llm.generate_tool_followup(
                history=history,
                user_message=request.message,
                tool_result_message=tool_msg,
            )
        else:
            answer = model_output.text or ""

        await self._memory.append_turn(
            session_id=session_id,
            user_message=request.message,
            assistant_message=answer,
        )

        return ChatResponse(
            session_id=session_id,
            answer=answer,
            sources=sources,
            booking=booking,
        )


def _resolve_target_document_ids(
    explicit_ids: list[str] | None,
    hints: list[str],
    documents: list[DocumentRecord],
) -> list[str] | None:
    """Resolve explicit IDs or filename hints to Document IDs (latest on collision)."""
    if explicit_ids:
        return explicit_ids
    if not hints:
        return None

    matched_ids: list[str] = []
    seen_filenames: set[str] = set()
    normalized_hints = [hint.strip().lower() for hint in hints if hint.strip()]

    for doc in documents:
        fname_lower = doc.filename.lower()
        if fname_lower in seen_filenames:
            continue
        if any(hint in fname_lower or fname_lower in hint for hint in normalized_hints):
            matched_ids.append(doc.id)
            seen_filenames.add(fname_lower)

    return matched_ids or None
