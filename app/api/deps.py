from collections.abc import AsyncGenerator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.booking import BookingService
from app.services.ingestion import DocumentIngestionService
from app.services.rag import ConversationalRAGService


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """Yield an AsyncSession from the application's session factory."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


def get_ingestion_service(request: Request) -> DocumentIngestionService:
    """Return the configured DocumentIngestionService."""
    service: DocumentIngestionService = request.app.state.ingestion_service
    return service


def get_rag_service(request: Request) -> ConversationalRAGService:
    """Return the configured ConversationalRAGService."""
    service: ConversationalRAGService = request.app.state.rag_service
    return service


def get_booking_service(request: Request) -> BookingService:
    """Return the configured BookingService."""
    service: BookingService = request.app.state.booking_service
    return service
