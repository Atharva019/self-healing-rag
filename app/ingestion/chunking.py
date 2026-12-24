import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    index: int
    page: int = 1
    heading: str = ""
    section_id: str = ""


SECTION = re.compile(r"\b[A-Z][A-Z0-9]{1,15}-\d+\b")
HEADING = re.compile(r"^(?:#{1,6}\s+|(?:\d+\.\s+)?[A-Z][A-Z0-9]+-\d+\b|\d+\.\s+.+\([A-Z]+-\d+\)$)")


def recursive_chunks(text: str, chunk_size_tokens: int = 500, overlap_tokens: int = 50) -> list[TextChunk]:
    """Keep sections, pages and tables intact, windowing only oversized prose."""
    if chunk_size_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_size_tokens must be positive and overlap less than chunk size")
    chunks = []
    heading = section_id = ""
    pending = []

    def flush():
        if pending:
            body = "\n\n".join(pending)
            chunks.append(TextChunk(f"{heading}\n{body}".strip(), len(chunks), page, heading, section_id))
            pending.clear()

    for page, content in enumerate(text.split("\f"), 1):
        for block in re.split(r"\n\s*\n|(?=^#{1,6}\s+)|(?=^[A-Z][A-Z0-9]+-\d+\b)", content, flags=re.M):
            lines = block.strip().splitlines()
            if not lines:
                continue
            if HEADING.match(lines[0]):
                flush()
                heading = lines.pop(0).lstrip("# ").strip()
                match = SECTION.search(heading)
                section_id = match.group() if match else ""
            body = "\n".join(lines).strip()
            if not body:
                continue
            words = body.split()
            if sum(len(p.split()) for p in pending) + len(words) > chunk_size_tokens:
                flush()
            if len(words) <= chunk_size_tokens or re.search(r"(?m)^\s*\|.*\|", body):
                pending.append(body)
                continue
            for start in range(0, len(words), chunk_size_tokens - overlap_tokens):
                pending.append(" ".join(words[start:start + chunk_size_tokens]))
                flush()
                if start + chunk_size_tokens >= len(words):
                    break
        flush()
    return chunks
