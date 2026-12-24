# Self-Critiquing RAG

A FastAPI RAG prototype that retrieves document chunks, generates a cited answer, and checks it with an LLM critic and an independent grounding validator. Unsupported answers can be reformulated and retried, then end in a safe refusal.

If you are learning the project, start with [the code-first course](docs/learning/course.md). It follows the current repository, names the functions to open, and ends each lesson with a prediction or a safe lab. The compact [lab sheet](docs/learning/exercises.md) is useful when you want to practice without changing production code.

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

Chunk size, overlap, top-k, model names, provider settings, upload limit, and attempt cap are environment-configurable. The default retrieval window is 5 chunks. The code default for `MAX_ATTEMPTS` is currently **1** (`app/config.py`), even though the workflow accepts at most 3 and the UI offers 1–3. Set `MAX_ATTEMPTS=3` if you want retries by default.

The local generation prompt uses explicit context boundaries and permits summarization and synthesis of facts across retrieved chunks while requiring citations. For higher-quality local synthesis, `qwen3:14b` is a recommended optional Ollama generator when the machine has enough memory; the installed `gemma4:12b` remains the default-compatible choice. Keep `gemma3:4b` as the critic.

This is intentionally a localhost prototype: it has no authentication, user isolation, or rate limiting. It does delete a document's Chroma chunks before its SQLite record, but ingestion can leave a SQLite record if vector insertion fails. Uploaded text is placed into prompts without prompt-injection sanitization. The critic and grounding validator provide useful signals, not a formal safety guarantee. Do not expose this deployment directly to untrusted users.

Run tests with `python -m pytest -q` from the repository's environment. On a fresh environment, install dependencies first with `pip install -r requirements.txt`.
