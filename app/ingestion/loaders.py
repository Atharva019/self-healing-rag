from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass(frozen=True)
class LoadedDocument:
    text: str
    filename: str
    source_type: str


def validate_filename(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or '(none)'}. Supported: pdf, docx, txt, md")
    return suffix


def load_document(content: bytes, filename: str) -> LoadedDocument:
    suffix = validate_filename(filename)
    if suffix == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(BytesIO(content)).pages
        text = "\n\n".join((page.extract_text() or "") for page in pages)
    elif suffix == ".docx":
        from docx import Document
        doc = Document(BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs)
    else:
        text = content.decode("utf-8-sig", errors="replace")
    text = "\n".join(line.strip() for line in text.replace("\r\n", "\n").splitlines())
    text = "\n".join(line for line in text.splitlines() if line).strip()
    if not text:
        raise ValueError("The document contains no extractable text")
    return LoadedDocument(text=text, filename=filename, source_type=suffix[1:])
