import math
import re
from collections.abc import Sequence

from app.schemas.document import ChunkingStrategy
from app.services.llm import LLMProvider

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def recursive_chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text recursively along natural boundaries with character overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", " ", ""]
    units = _split_with_separators(cleaned, separators, chunk_size)
    return _merge_units_with_overlap(units, chunk_size, chunk_overlap)


def _split_with_separators(
    text: str,
    separators: list[str],
    chunk_size: int,
) -> list[str]:
    """Break text into pieces <= chunk_size using the coarsest effective separator."""
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_with_separators(text, remaining_seps, chunk_size)

    units: list[str] = []
    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else f"{part}{sep}"
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= chunk_size:
            units.append(piece)
        else:
            units.extend(_split_with_separators(piece, remaining_seps, chunk_size))
    return units


def _merge_units_with_overlap(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Merge small units into chunks up to chunk_size, preserving tail overlap."""
    chunks: list[str] = []
    current = ""

    for unit in units:
        candidate = unit if not current else f"{current} {unit}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            current = f"{overlap_tail} {unit}".strip() if overlap_tail else unit
            if len(current) > chunk_size:
                chunks.append(unit)
                current = ""
        else:
            chunks.append(unit)

    if current:
        chunks.append(current)
    return chunks


async def semantic_chunk_text(
    text: str,
    llm: LLMProvider,
    similarity_threshold: float = 0.75,
    max_chunk_size: int = 1500,
) -> list[str]:
    """Group adjacent sentences by embedding similarity, splitting at topic shifts."""
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if len(raw_sentences) <= 1:
        return recursive_chunk_text(cleaned, chunk_size=max_chunk_size, chunk_overlap=0)

    # For large documents, group sentences into small base segments to stay within
    # embedding API rate limits (e.g. 100 RPM on free tier).
    sentences = _coarsen_sentences(raw_sentences, max_segments=40)

    embeddings = await llm.embed_texts(sentences)
    chunks: list[str] = []
    current_group: list[str] = [sentences[0]]
    current_len = len(sentences[0])

    for idx in range(1, len(sentences)):
        sentence = sentences[idx]
        sim = _cosine_similarity(embeddings[idx - 1], embeddings[idx])
        would_exceed = current_len + 1 + len(sentence) > max_chunk_size

        if sim < similarity_threshold or would_exceed:
            chunks.append(" ".join(current_group))
            current_group = [sentence]
            current_len = len(sentence)
        else:
            current_group.append(sentence)
            current_len += 1 + len(sentence)

    if current_group:
        chunks.append(" ".join(current_group))
    return chunks


def _coarsen_sentences(sentences: list[str], max_segments: int) -> list[str]:
    """Group sentences into at most `max_segments` segments when documents are large."""
    if len(sentences) <= max_segments:
        return sentences
    group_size = math.ceil(len(sentences) / max_segments)
    return [
        " ".join(sentences[i : i + group_size])
        for i in range(0, len(sentences), group_size)
    ]


async def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    llm: LLMProvider,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    similarity_threshold: float = 0.75,
) -> list[str]:
    """Dispatch text splitting to the selected ChunkingStrategy."""
    if strategy == ChunkingStrategy.RECURSIVE:
        return recursive_chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return await semantic_chunk_text(
        text,
        llm=llm,
        similarity_threshold=similarity_threshold,
    )
