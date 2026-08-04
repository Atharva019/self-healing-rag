# Self-Critiquing RAG

A FastAPI RAG prototype that retrieves document chunks, generates a cited answer, and checks it with an LLM critic and an independent grounding validator. Unsupported answers are reformulated and retried, with a hard three-attempt ceiling and a safe refusal.

## Architecture

~~~text
POST /ingest -> loader -> 500/50 token chunks -> MiniLM -> ChromaDB
POST /query  -> retrieve -> generate -> critique (LLM + NLI)
                                  retry -> reformulate -> retrieve
                                  cap   -> refusal
~~~

The vector store is one persistent documents collection. Each chunk carries document_id, filename, and chunk index metadata; SQLite stores document-level ingestion records. Embedding, generation, critique, and grounding components are configurable through the application settings.

## Run locally

~~~bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
~~~

Open http://localhost:8000/docs, upload PDF/DOCX/TXT/Markdown, then query it. Application data is stored under ./data.

## Configuration and limitations

Chunk size, overlap, top-k, model names, provider settings, upload limit, and attempt cap are environment-configurable. This is intentionally a localhost prototype: it has no authentication, user isolation, rate limiting, document deletion, or prompt-injection sanitization. The critic and grounding validator provide independent signals but are not a formal safety guarantee. Do not expose this deployment directly to untrusted users.

Run tests with pytest.
