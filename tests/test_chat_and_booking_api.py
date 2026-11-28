from httpx import AsyncClient

from app.schemas.chat import BookingToolArgs
from tests.conftest import FakeLLMProvider, InMemorySessionMemory


async def test_health_endpoint(client: AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_multi_turn_rag_and_document_name_filtering(
    client: AsyncClient,
    fake_llm: FakeLLMProvider,
    fake_memory: InMemorySessionMemory,
) -> None:
    await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("resume.txt", b"Candidate knows Python and FastAPI.", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )
    await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("policy.txt", b"Interview policy has two rounds.", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )

    # Turn 1: targeted document by filename in query
    resp1 = await client.post(
        "/api/v1/chat",
        json={"session_id": "sess-1", "message": "From resume.txt, what skills are listed?"},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert len(body1["sources"]) == 1
    assert body1["sources"][0]["filename"] == "resume.txt"

    # Turn 2: follow-up query sees prior turn in Redis/Session memory
    resp2 = await client.post(
        "/api/v1/chat",
        json={"session_id": "sess-1", "message": "Tell me more about that."},
    )
    assert resp2.status_code == 200
    assert len(fake_llm.last_routing_history) == 2
    assert "resume.txt" in fake_llm.last_standalone_query
    assert len(fake_memory.sessions["sess-1"]) == 4


async def test_conversational_interview_booking_flow(
    client: AsyncClient,
    fake_llm: FakeLLMProvider,
) -> None:
    # Turn 1: partial info -> assistant asks for missing fields
    fake_llm.next_answer = "Sure! Please share your email, preferred date, and time."
    r1 = await client.post(
        "/api/v1/chat",
        json={"session_id": "book-1", "message": "Hi, I am Suman and want to book an interview."},
    )
    assert r1.status_code == 200
    assert r1.json()["booking"] is None

    # Turn 2: invalid email -> rejected cleanly, nothing persisted
    fake_llm.next_tool_call = BookingToolArgs(
        name="Suman",
        email="bad-email",
        date="2027-01-15",
        time="14:00",
    )
    r2 = await client.post(
        "/api/v1/chat",
        json={"session_id": "book-1", "message": "Email bad-email, 2027-01-15 at 14:00"},
    )
    assert r2.status_code == 200
    assert r2.json()["booking"] is None
    assert "validation failed" in r2.json()["answer"].lower()

    # Turn 3: valid details -> persisted to DB
    fake_llm.next_tool_call = BookingToolArgs(
        name="Suman",
        email="suman@example.com",
        date="2027-01-15",
        time="14:00",
    )
    r3 = await client.post(
        "/api/v1/chat",
        json={"session_id": "book-1", "message": "Actually use suman@example.com"},
    )
    assert r3.status_code == 200
    booking = r3.json()["booking"]
    assert booking is not None
    assert booking["email"] == "suman@example.com"
    assert booking["date"] == "2027-01-15"

    bookings_resp = await client.get("/api/v1/bookings")
    assert bookings_resp.status_code == 200
    assert len(bookings_resp.json()) == 1
    assert bookings_resp.json()[0]["id"] == booking["id"]


async def test_auto_generated_session_id_and_explicit_document_ids(
    client: AsyncClient,
    fake_llm: FakeLLMProvider,
) -> None:
    d1 = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("doc1.txt", b"Python FastAPI details.", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )
    d2 = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("doc2.txt", b"Python Django details.", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )
    doc2_id = d2.json()["document"]["id"]
    assert d1.status_code == 201 and d2.status_code == 201

    # Turn 1 without session_id -> server generates one, and honors explicit document_ids
    r1 = await client.post(
        "/api/v1/chat",
        json={"message": "Tell me about Python", "document_ids": [doc2_id]},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    generated_session_id = body1["session_id"]
    assert generated_session_id
    assert len(body1["sources"]) == 1
    assert body1["sources"][0]["document_id"] == doc2_id

    # Turn 2 with the returned session_id -> continues the same session
    r2 = await client.post(
        "/api/v1/chat",
        json={"session_id": generated_session_id, "message": "Tell me more about that."},
    )
    assert r2.status_code == 200
    assert r2.json()["session_id"] == generated_session_id
    assert len(fake_llm.last_routing_history) == 2
