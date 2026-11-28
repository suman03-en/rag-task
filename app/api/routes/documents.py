from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, get_ingestion_service
from app.schemas.document import ChunkingStrategy, DocumentResponse, IngestResponse
from app.services.ingestion import DocumentIngestionService
from app.services.text_extractor import EmptyDocumentError, UnsupportedFileTypeError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    file: Annotated[UploadFile, File(description="A .pdf or .txt file to ingest.")],
    db: Annotated[AsyncSession, Depends(get_db)],
    service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
    chunking_strategy: Annotated[
        ChunkingStrategy,
        Form(description="Chunking strategy: 'recursive' or 'semantic'."),
    ] = ChunkingStrategy.RECURSIVE,
    chunk_size: Annotated[int | None, Form(gt=0)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0)] = None,
) -> IngestResponse:
    """Upload a .pdf or .txt Document, chunk, embed into Qdrant, and save metadata."""
    filename = file.filename or "untitled"
    content = await file.read()
    try:
        document = await service.ingest(
            db=db,
            filename=filename,
            content_type=file.content_type or "application/octet-stream",
            content=content,
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (UnsupportedFileTypeError, EmptyDocumentError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return IngestResponse(document=document)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    db: Annotated[AsyncSession, Depends(get_db)],
    service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
) -> list[DocumentResponse]:
    """List all ingested Documents ordered newest first."""
    return await service.list_documents(db=db)
