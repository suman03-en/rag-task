from httpx import AsyncClient

from tests.conftest import InMemoryVectorStore


def _build_minimal_pdf(text: str) -> bytes:
    """Build a minimal valid 1-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray()
    for obj in objects:
        offsets.append(len(header) + len(body))
        body.extend(obj)
    xref_pos = len(header) + len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for offset in offsets:
        xref.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    return header + bytes(body) + b"".join(xref) + trailer


async def test_ingest_txt_and_pdf_with_both_strategies(
    client: AsyncClient,
    fake_vector_store: InMemoryVectorStore,
) -> None:
    txt_resp = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("notes.txt", b"FastAPI and Python backend guide.", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )
    assert txt_resp.status_code == 201
    txt_doc = txt_resp.json()["document"]
    assert txt_doc["filename"] == "notes.txt"
    assert txt_doc["chunking_strategy"] == "recursive"
    assert txt_doc["chunk_count"] >= 1

    pdf_bytes = _build_minimal_pdf("Palm Mind interview policy details.")
    pdf_resp = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        data={"chunking_strategy": "semantic"},
    )
    assert pdf_resp.status_code == 201
    pdf_doc = pdf_resp.json()["document"]
    assert pdf_doc["filename"] == "policy.pdf"
    assert pdf_doc["chunking_strategy"] == "semantic"
    assert pdf_doc["chunk_count"] == 1

    assert len(fake_vector_store.records) == txt_doc["chunk_count"] + pdf_doc["chunk_count"]

    list_resp = await client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 2


async def test_ingest_rejects_unsupported_and_empty_files(client: AsyncClient) -> None:
    bad_ext = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("image.png", b"1234", "image/png")},
        data={"chunking_strategy": "recursive"},
    )
    assert bad_ext.status_code == 400

    empty_txt = await client.post(
        "/api/v1/documents/ingest",
        files={"file": ("empty.txt", b"   \n  ", "text/plain")},
        data={"chunking_strategy": "recursive"},
    )
    assert empty_txt.status_code == 400
