import pytest

from app.services.chunking import recursive_chunk_text, semantic_chunk_text
from tests.conftest import FakeLLMProvider


def test_recursive_chunking_respects_size_and_overlap() -> None:
    text = (
        "First paragraph about FastAPI and Python.\n\n"
        "Second paragraph about Qdrant vector search.\n\n"
        "Third paragraph about Redis session memory."
    )
    chunks = recursive_chunk_text(text, chunk_size=60, chunk_overlap=10)
    assert len(chunks) >= 2
    assert all(len(c) <= 60 for c in chunks)


def test_recursive_chunking_rejects_invalid_params() -> None:
    with pytest.raises(ValueError, match="positive"):
        recursive_chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_chunk_text("hello", chunk_size=50, chunk_overlap=50)


async def test_semantic_chunking_splits_on_topic_shift(fake_llm: FakeLLMProvider) -> None:
    text = (
        "Python is great for backend APIs. FastAPI makes typed endpoints easy. "
        "The interview policy requires two technical rounds."
    )
    chunks = await semantic_chunk_text(
        text,
        llm=fake_llm,
        similarity_threshold=0.75,
        max_chunk_size=500,
    )
    # First two sentences share the [1, 0, 0] topic vector; third shifts to [0, 1, 0].
    assert len(chunks) == 2
    assert "FastAPI" in chunks[0]
    assert "interview policy" in chunks[1]
