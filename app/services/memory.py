import json
from typing import Protocol

from redis.asyncio import Redis

from app.schemas.chat import ChatMessage


class SessionMemory(Protocol):
    """Protocol for persisting and retrieving Session message history."""

    async def get_history(self, session_id: str, limit: int) -> list[ChatMessage]:
        """Return up to the latest `limit` messages for a Session."""
        ...

    async def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Append a user + assistant turn and refresh Session TTL."""
        ...


class RedisSessionMemory:
    """Redis-backed SessionMemory storing JSON message lists with a sliding TTL."""

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int = 86400,
    ) -> None:
        self._client: Redis = Redis.from_url(redis_url, decode_responses=True)
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:session:{session_id}"

    async def get_history(self, session_id: str, limit: int) -> list[ChatMessage]:
        raw = await self._client.get(self._key(session_id))
        if not raw:
            return []
        items: list[dict[str, str]] = json.loads(raw)
        messages = [ChatMessage.model_validate(item) for item in items]
        return messages[-limit:] if limit > 0 else messages

    async def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        key = self._key(session_id)
        raw = await self._client.get(key)
        items: list[dict[str, str]] = json.loads(raw) if raw else []
        items.append(ChatMessage(role="user", content=user_message).model_dump())
        items.append(ChatMessage(role="assistant", content=assistant_message).model_dump())
        await self._client.set(key, json.dumps(items), ex=self._ttl_seconds)

    async def ping(self) -> bool:
        """Check Redis connectivity."""
        return bool(await self._client.ping())

    async def close(self) -> None:
        """Close the Redis connection pool."""
        await self._client.aclose()
