# 1. Split Storage Across Qdrant, PostgreSQL, and Redis

Status: accepted

We split persistence across three specialized stores rather than using a single database (such as PostgreSQL with `pgvector` or a NoSQL-only store): Qdrant for `Chunk` embeddings and payload-filtered vector search, PostgreSQL for `Document` metadata and `Booking` records, and Redis for `Session` conversation history.

## Considered Options

- **PostgreSQL + `pgvector`**: Fewer moving parts, but the task requires a dedicated vector store (Pinecone, Qdrant, Weaviate, or Milvus).
- **Pinecone / Weaviate / Milvus**: Valid vector store alternatives; Qdrant was chosen because it runs cleanly in a local Docker container with zero external API keys while remaining configurable for Qdrant Cloud.
- **SQLite / MongoDB for metadata**: Viable, but PostgreSQL provides strict relational schemas and async SQLAlchemy 2.0 support alongside Docker Compose.

## Consequences

- Local development and verification require Docker Compose to run Qdrant, PostgreSQL, and Redis together.
- Deleting or updating a `Document` in the future must coordinate both PostgreSQL and Qdrant.
