import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentRecord
from app.schemas.document import ChunkingStrategy, DocumentResponse
from app.services.chunking import chunk_text
from app.services.llm import LLMProvider
from app.services.text_extractor import extract_text
from app.services.vector_store import ChunkRecord, VectorStore


class DocumentIngestionService:
    """Coordinates text extraction, chunking, embedding, Qdrant upsert, and DB metadata."""

    def __init__(
        self,
        llm: LLMProvider,
        vector_store: VectorStore,
        default_chunk_size: int = 1000,
        default_chunk_overlap: int = 200,
        semantic_similarity_threshold: float = 0.75,
    ) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._default_chunk_size = default_chunk_size
        self._default_chunk_overlap = default_chunk_overlap
        self._semantic_similarity_threshold = semantic_similarity_threshold

    async def ingest(
        self,
        db: AsyncSession,
        filename: str,
        content_type: str,
        content: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentResponse:
        """Extract text, chunk, embed, store in Qdrant, and persist Document metadata."""
        text = extract_text(filename=filename, content=content)
        chunks = await chunk_text(
            text=text,
            strategy=strategy,
            llm=self._llm,
            chunk_size=chunk_size if chunk_size is not None else self._default_chunk_size,
            chunk_overlap=(
                chunk_overlap if chunk_overlap is not None else self._default_chunk_overlap
            ),
            similarity_threshold=self._semantic_similarity_threshold,
        )
        embeddings = await self._llm.embed_texts(chunks)

        document_id = str(uuid.uuid4())
        chunk_records = [
            ChunkRecord(
                document_id=document_id,
                filename=filename,
                chunk_index=idx,
                text=chunk,
                vector=vector,
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        await self._vector_store.upsert_chunks(chunk_records)

        record = DocumentRecord(
            id=document_id,
            filename=filename,
            content_type=content_type,
            chunking_strategy=strategy.value,
            chunk_count=len(chunk_records),
        )
        db.add(record)
        await db.commit()
        await db.refresh(record)
        return DocumentResponse.model_validate(record)

    async def list_documents(self, db: AsyncSession) -> list[DocumentResponse]:
        """Return all ingested Documents ordered newest first."""
        stmt = select(DocumentRecord).order_by(DocumentRecord.uploaded_at.desc())
        rows = (await db.execute(stmt)).scalars().all()
        return [DocumentResponse.model_validate(row) for row in rows]
