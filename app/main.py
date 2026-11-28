from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import chat, documents, health
from app.core.config import Settings, get_settings
from app.db.base import create_engine_and_sessionmaker, init_db
from app.services.booking import BookingService
from app.services.ingestion import DocumentIngestionService
from app.services.llm import GeminiProvider, LLMProvider
from app.services.memory import RedisSessionMemory, SessionMemory
from app.services.rag import ConversationalRAGService
from app.services.vector_store import QdrantVectorStore, VectorStore


def create_app(
    settings: Settings | None = None,
    llm_override: LLMProvider | None = None,
    vector_store_override: VectorStore | None = None,
    memory_override: SessionMemory | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        engine, session_factory = create_engine_and_sessionmaker(cfg.database_url)
        await init_db(engine)

        llm: LLMProvider = llm_override or GeminiProvider(
            api_key=cfg.gemini_api_key,
            llm_model=cfg.gemini_llm_model,
            embedding_model=cfg.gemini_embedding_model,
            embedding_fallback_model=cfg.gemini_embedding_fallback_model,
        )
        vector_store: VectorStore = vector_store_override or QdrantVectorStore(
            url=cfg.qdrant_url,
            collection_name=cfg.qdrant_collection_name,
            api_key=cfg.qdrant_api_key,
        )
        memory: SessionMemory = memory_override or RedisSessionMemory(
            redis_url=cfg.redis_url,
            ttl_seconds=cfg.redis_session_ttl_seconds,
        )
        booking_service = BookingService()

        app.state.session_factory = session_factory
        app.state.booking_service = booking_service
        app.state.ingestion_service = DocumentIngestionService(
            llm=llm,
            vector_store=vector_store,
            default_chunk_size=cfg.default_chunk_size,
            default_chunk_overlap=cfg.default_chunk_overlap,
            semantic_similarity_threshold=cfg.semantic_similarity_threshold,
        )
        app.state.rag_service = ConversationalRAGService(
            llm=llm,
            vector_store=vector_store,
            memory=memory,
            booking_service=booking_service,
            history_window=cfg.chat_history_window,
            top_k=cfg.top_k_chunks,
        )

        yield

        if isinstance(vector_store, QdrantVectorStore):
            await vector_store.close()
        if isinstance(memory, RedisSessionMemory):
            await memory.close()
        await engine.dispose()

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(documents.router, prefix=cfg.api_v1_prefix)
    app.include_router(chat.router, prefix=cfg.api_v1_prefix)
    return app


app = create_app()
