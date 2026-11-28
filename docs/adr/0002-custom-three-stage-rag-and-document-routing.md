# 2. Custom Three-Stage RAG Pipeline and Document Name Resolution

Status: accepted

We implement a custom three-stage conversational RAG pipeline (Contextualize & Route → Retrieve → Respond / Book) without `RetrievalQAChain`, and resolve natural-language `Document` references against PostgreSQL before filtering Qdrant.

## Considered Options

- **Single-shot retrieval on raw user message**: Simpler and lower latency, but fails on multi-turn follow-up queries (e.g., *"What about the second requirement?"*) and cannot filter by `Document` names mentioned in prose.
- **Per-session document isolation**: Would prevent cross-session querying of previously uploaded `Document`s.

## Consequences

- Each chat turn performs a fast structured-output call to `gemini-3.5-flash-lite` to rewrite follow-ups into a standalone query, extract any referenced `Document` filename hints, and decide whether retrieval is needed.
- Filename hints are matched case-insensitively against PostgreSQL `Document` metadata (preferring the most recent upload on collisions and falling back to all `Document`s if none match).
