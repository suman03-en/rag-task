# Palm Mind RAG & Booking Backend

Backend service providing document ingestion with selectable chunking strategies and a conversational RAG assistant that supports multi-turn Q&A and interview booking.

## Language

**Document**:
An uploaded `.pdf` or `.txt` file whose extracted text is divided into Chunks and indexed for retrieval, with its metadata persisted in PostgreSQL.
_Avoid_: File, attachment, blob

**Chunk**:
A contiguous segment of extracted text from a Document, stored alongside its embedding vector and source metadata in Qdrant.
_Avoid_: Snippet, passage, fragment

**Chunking Strategy**:
The selectable algorithm (`recursive` or `semantic`) applied during ingestion to split a Document's text into Chunks.
_Avoid_: Splitter, parser

**Session**:
A multi-turn conversation identified by a `session_id`, whose message history is persisted in Redis.
_Avoid_: Thread, chat, room

**Booking**:
A scheduled interview record containing a candidate's `name`, `email`, `date`, and `time`, persisted in PostgreSQL once collected and validated through conversation.
_Avoid_: Appointment, reservation, schedule
