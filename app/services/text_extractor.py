from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file is not a supported .pdf or .txt file."""


class EmptyDocumentError(ValueError):
    """Raised when no extractable text is found in an uploaded Document."""


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def extract_text(filename: str, content: bytes) -> str:
    """Extract plain text from a .pdf or .txt file payload."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or 'none'}'. Only .pdf and .txt are allowed."
        )

    if ext == ".txt":
        text = content.decode("utf-8", errors="replace").strip()
    else:
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(page.strip() for page in pages if page.strip()).strip()

    if not text:
        raise EmptyDocumentError(f"Document '{filename}' contains no extractable text.")
    return text
