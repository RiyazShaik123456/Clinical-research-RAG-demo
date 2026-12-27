"""Read PDF or Word files and split them into chunks that keep their source details."""
import io
import uuid

from docx import Document
from pypdf import PdfReader

DOC_TYPES = ("trial_report", "regulatory", "publication")


def read_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return [(n, page.extract_text() or "") for n, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1)]
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        parts += [" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows]
        return [(1, "\n".join(parts))]  # Word files have no fixed page numbers
    raise ValueError("Only .pdf and .docx files are supported")


def split(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    words, chunks, current = text.split(), [], []
    for word in words:
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            tail = " ".join(current)[-overlap:].split()[1:] if overlap else []
            current = tail
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(filename: str, data: bytes, doc_type: str) -> list[dict]:
    return [
        {"id": str(uuid.uuid4()), "source": filename, "doc_type": doc_type, "page": page, "text": chunk}
        for page, text in read_pages(filename, data)
        for chunk in split(text)
    ]
