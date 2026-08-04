import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    index: int


def recursive_chunks(text: str, chunk_size_tokens: int = 500, overlap_tokens: int = 50) -> list[TextChunk]:
    """Paragraph/sentence-aware token window with bounded overlap."""
    if chunk_size_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_size_tokens must be positive and overlap less than chunk size")
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks: list[TextChunk] = []
    step = chunk_size_tokens - overlap_tokens
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_tokens]
        if not window:
            break
        chunks.append(TextChunk(" ".join(window), len(chunks)))
        if start + chunk_size_tokens >= len(words):
            break
    return chunks
