import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass(frozen=True)
class LoadedDocument:
    text: str
    filename: str
    source_type: str


def validate_filename(filename: str) -> str:
    if (not filename or len(filename.encode()) > 255 or filename != filename.strip()
            or re.search(r'[/\\:\x00-\x1f\x7f<>"\u202a-\u202e]', filename)):
        raise ValueError("Unsafe filename")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Supported file types are pdf, docx, txt and md")
    return suffix


def load_document(content: bytes, filename: str) -> LoadedDocument:
    suffix = validate_filename(filename)
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader
            if not content.startswith(b"%PDF-"):
                raise ValueError
            pages = PdfReader(BytesIO(content)).pages
            text = "\f".join(page.extract_text() or "" for page in pages)
        elif suffix == ".docx":
            from docx import Document
            from docx.table import Table
            with ZipFile(BytesIO(content)) as archive:
                if sum(f.file_size for f in archive.infolist()) > 50 * 1024**2:
                    raise ValueError
            blocks = []
            for item in Document(BytesIO(content)).iter_inner_content():
                if isinstance(item, Table):
                    blocks.append("\n".join("| " + " | ".join(c.text for c in row.cells) + " |"
                                            for row in item.rows))
                else:
                    prefix = "## " if item.style and item.style.name.startswith("Heading") else ""
                    blocks.append(prefix + item.text)
            text = "\n\n".join(blocks)
        else:
            text = content.decode("utf-8-sig")
            if "\x00" in text or content.startswith((b"%PDF-", b"PK\x03\x04")):
                raise ValueError
    except Exception as exc:
        raise ValueError("Invalid or unreadable document for the selected file type") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ValueError("The document contains no extractable text")
    return LoadedDocument(text=text, filename=filename, source_type=suffix[1:])
