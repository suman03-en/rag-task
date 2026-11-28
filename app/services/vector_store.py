import uuid
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)

from app.schemas.chat import SourceChunk


@dataclass(frozen=True)
class ChunkRecord:
    """Chunk payload and embedding vector prepared for vector store upsert."""

    document_id: str
    filename: str
    chunk_index: int
    text: str
    vector: list[float]


class VectorStore(Protocol):
    """Protocol for vector storage and filtered similarity search."""

    async def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        """Persist Chunk vectors and metadata payloads."""
        ...

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[SourceChunk]:
        """Search for top-k matching Chunks, optionally filtered by document_ids."""
        ...


class QdrantVectorStore:
    """Qdrant-backed VectorStore implementation."""

    def __init__(
        self,
        url: str,
        collection_name: str,
        api_key: str | None = None,
    ) -> None:
        self._client = AsyncQdrantClient(url=url, api_key=api_key or None)
        self._collection_name = collection_name

    async def _ensure_collection(self, vector_size: int) -> None:
        exists = await self._client.collection_exists(self._collection_name)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    async def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        await self._ensure_collection(vector_size=len(chunks[0].vector))
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk.document_id}:{chunk.chunk_index}")),
                vector=chunk.vector,
                payload={
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk in chunks
        ]
        await self._client.upsert(collection_name=self._collection_name, points=points)

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[SourceChunk]:
        exists = await self._client.collection_exists(self._collection_name)
        if not exists:
            return []

        query_filter: Filter | None = None
        if document_ids:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=document_ids),
                    )
                ]
            )

        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[SourceChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                SourceChunk(
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                )
            )
        return results

    async def close(self) -> None:
        """Close the underlying Qdrant client."""
        await self._client.close()
