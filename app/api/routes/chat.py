from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_booking_service, get_db, get_rag_service
from app.schemas.chat import BookingResponse, ChatRequest, ChatResponse
from app.services.booking import BookingService
from app.services.rag import ConversationalRAGService

router = APIRouter(tags=["chat & bookings"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    service: Annotated[ConversationalRAGService, Depends(get_rag_service)],
) -> ChatResponse:
    """Handle multi-turn RAG queries and conversational interview Booking."""
    return await service.handle_chat(db=db, request=payload)


@router.get("/bookings", response_model=list[BookingResponse])
async def list_bookings(
    db: Annotated[AsyncSession, Depends(get_db)],
    service: Annotated[BookingService, Depends(get_booking_service)],
) -> list[BookingResponse]:
    """List all persisted interview Bookings ordered newest first."""
    return await service.list_bookings(db=db)
