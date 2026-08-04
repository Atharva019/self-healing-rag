# Phase 1 — Ingestion

## What was built
POST /ingest accepts PDF, DOCX, TXT, and Markdown. load_document normalizes each format, recursive_chunks creates configurable 500/50 windows, MiniLM embeds locally, and Chroma stores vectors with source metadata. SQLite records document id, filename, timestamp, and chunk count.

## Why this design
A single collection with document metadata is simpler for a local multi-document prototype than creating collections dynamically. Chunk settings live in Settings because retrieval quality is a tuning parameter.

## Interview question
Q: Why spend time on chunking? A: Chunk boundaries control whether retrieval returns a complete claim. Oversized chunks dilute relevance and undersized chunks lose context, so this project exposes a tunable baseline.

## Limitation
The splitter is a lightweight whitespace window rather than a tokenizer-aware semantic splitter, so token counts are approximate.

## Walkthrough
~~~python
chunks = recursive_chunks(loaded.text, settings.chunk_size_tokens,
                          settings.chunk_overlap_tokens)
record = metadata.add_document(loaded.filename, len(chunks))
vectors.add([chunk.text for chunk in chunks],
            record["document_id"], loaded.filename)
~~~
