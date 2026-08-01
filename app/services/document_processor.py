import io
import uuid
from pathlib import Path

from PyPDF2 import PdfReader


def parse_document(file_content: bytes, filename: str) -> tuple[str, str]:
    """Parse document content and return (text, file_type)"""
    suffix = Path(filename).suffix.lower()

    match suffix:
        case ".pdf":
            return _parse_pdf(file_content), "pdf"
        case ".txt":
            return file_content.decode("utf-8"), "txt"
        case _:
            raise ValueError(f"Unsupported file type: {suffix}")


def _parse_pdf(content: bytes) -> str:
    """Extract text from PDF bytes"""
    reader = PdfReader(io.BytesIO(content))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append(f"[Page {i + 1}]\n{text}")
    return "\n\n".join(pages)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    source_filename: str = "",
) -> list[dict]:
    """Split text into overlapping chunks with metadata"""
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        chunk_text_content = text[start:end].strip()

        if chunk_text_content:
            chunks.append(
                {
                    "text": chunk_text_content,
                    "metadata": {
                        "source": source_filename,
                        "chunk_index": len(chunks),
                        "start_char": start,
                        "end_char": end,
                    },
                }
            )

        if end >= text_length:
            break

        start = end - chunk_overlap

    return chunks


def generate_doc_id(filename: str) -> str:
    """Generate a unique document ID"""
    short_uuid = uuid.uuid4().hex[:8]
    clean_name = Path(filename).stem.lower().replace(" ", "_")[:30]
    return f"{clean_name}_{short_uuid}"
