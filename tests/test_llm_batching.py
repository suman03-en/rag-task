from types import SimpleNamespace

import pytest
from google.genai import errors

from app.services.llm import GeminiProvider


async def test_gemini_provider_batches_embeddings_at_100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = GeminiProvider(api_key="test-key")
    recorded_batch_sizes: list[int] = []

    async def fake_embed_content(*, model: str, contents: list[str]) -> SimpleNamespace:
        recorded_batch_sizes.append(len(contents))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(i)]) for i, _ in enumerate(contents)]
        )

    monkeypatch.setattr(provider._client.aio.models, "embed_content", fake_embed_content)

    texts = [f"sentence {i}" for i in range(235)]
    vectors = await provider.embed_texts(texts)

    assert recorded_batch_sizes == [100, 100, 35]
    assert len(vectors) == 235


async def test_gemini_provider_retries_on_429_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    provider = GeminiProvider(
        api_key="test-key",
        embedding_fallback_model=None,
        max_embed_retries=2,
        sleep_fn=fake_sleep,
    )
    attempts = 0

    async def flaky_embed_content(*, model: str, contents: list[str]) -> SimpleNamespace:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise errors.ClientError(
                429,
                {"error": {"message": "Quota exceeded. Please retry in 12.5s."}},
                None,
            )
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 2.0])])

    monkeypatch.setattr(provider._client.aio.models, "embed_content", flaky_embed_content)

    vectors = await provider.embed_texts(["hello"])
    assert vectors == [[1.0, 2.0]]
    assert sleeps == [13.5]


async def test_gemini_provider_falls_back_to_embedding_2_on_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    provider = GeminiProvider(
        api_key="test-key",
        embedding_model="gemini-embedding-001",
        embedding_fallback_model="gemini-embedding-2",
        sleep_fn=fake_sleep,
    )
    called_models: list[str] = []

    async def fallback_embed_content(*, model: str, contents: list[str]) -> SimpleNamespace:
        called_models.append(model)
        if model == "gemini-embedding-001":
            raise errors.ClientError(
                429,
                {"error": {"message": "Quota exceeded. Please retry in 25s."}},
                None,
            )
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])])

    monkeypatch.setattr(provider._client.aio.models, "embed_content", fallback_embed_content)

    vectors = await provider.embed_texts(["hello"])
    assert vectors == [[3.0, 4.0]]
    assert called_models == ["gemini-embedding-001", "gemini-embedding-2"]
    assert sleeps == []
