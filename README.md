# Palm Mind RAG & Booking Backend

Modular FastAPI backend providing:
1. **Document Ingestion API** (`POST /api/v1/documents/ingest`) for `.pdf` and `.txt` files with selectable `recursive` or `semantic` chunking, `gemini-embedding-001` embeddings stored in **Qdrant**, and metadata persisted in **PostgreSQL**.
2. **Conversational RAG API** (`POST /api/v1/chat`) implementing a custom 3-stage pipeline (**Contextualize & Route → Retrieve → Respond / Book**) without `RetrievalQAChain`, backed by **Redis** session memory, `gemini-3.5-flash-lite`, natural-language document filename resolution, and validated interview booking persistence.

## Architecture Docs

- Domain terms: [GLOSSARY.md](./GLOSSARY.md)
- Decisions:
  - [ADR 0001: Split Storage Across Qdrant, PostgreSQL, and Redis](./docs/adr/0001-qdrant-postgres-redis-storage.md)
  - [ADR 0002: Custom Three-Stage RAG Pipeline and Document Name Resolution](./docs/adr/0002-custom-three-stage-rag-and-document-routing.md)

## Quick Start

### 1. Start Infrastructure (PostgreSQL, Qdrant, Redis)

```bash
docker compose up -d
```

### 2. Configure Environment

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env
```

### 3. Install Dependencies & Run API

```bash
uv sync
uv run uvicorn app.main:app --reload
```

API docs will be available at `http://localhost:8000/docs`.

## Endpoints

- `POST /api/v1/documents/ingest` — Upload `.pdf` or `.txt` with `chunking_strategy` (`recursive` | `semantic`)
- `GET /api/v1/documents` — List ingested documents
- `POST /api/v1/chat` — Multi-turn conversational RAG & interview booking (`session_id`, `message`, optional `document_ids`)
- `GET /api/v1/bookings` — List persisted interview bookings
- `GET /health` — Health check

### Example Requests

```bash
# Ingest a document with semantic chunking
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "file=@resume.pdf" \
  -F "chunking_strategy=semantic"

# Ask a question targeting a specific document
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "From resume.pdf, what are the key skills?"}'

# Book an interview
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "Book an interview for Suman (suman@example.com) on 2027-01-15 at 14:00."}'
```

## Verification

```bash
uv run pytest
uv run ruff check .
uv run mypy app tests
```
