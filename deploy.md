# Deployment — Prototype Stage

## 1. Current target: local only

This project is being built as a portfolio prototype, not a hosted product.
"Deployment" for Phases 1–4 means: runs correctly on Atharva's machine via
`uvicorn`, driven through FastAPI's Swagger UI (`/docs`). Do not add hosting,
CI/CD, or containerization until the core graph logic (Phases 1–3) is solid —
see `phases.md`. Infrastructure work before the core deliverable works is
wasted effort on a project whose value is the LangGraph loop, not the ops
setup.

## 2. Local run instructions (fill in as built)

```bash
# Environment setup
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Environment variables (.env, never committed)
ANTHROPIC_API_KEY=...

# Run
uvicorn app.main:app --reload
# → open http://localhost:8000/docs
```

The first embedding and NLI calls download HuggingFace weights. ChromaDB and
SQLite persist under DATA_DIR (default ./data). Run pytest for local tests.

## 3. Optional: Docker Compose (nice-to-have, not required)

A `docker-compose.yml` that runs the FastAPI app + persists ChromaDB/SQLite
to a local volume is a reasonable Phase 4 polish item — it makes the project
portable enough to demo on a different machine without a manual setup walk-
through. Not required for the core deliverable to be "done."

## 4. Optional Phase 5+: minimal UI

If a Streamlit frontend gets added, it runs as a separate process hitting
the FastAPI `/query` and `/ingest` endpoints — keep it a thin client, not a
place where any RAG/graph logic lives. The backend should be fully
functional and demoable via Swagger UI with zero frontend code.

## 5. If this ever goes beyond local (explicitly not now)

Would need, in rough order: auth on the API, per-user document/session
isolation, a persistent vector store beyond local ChromaDB (or ChromaDB in
server mode), secrets management beyond `.env`, and a revisit of
`security.md` — none of this is in scope for the current prototype and
shouldn't be built preemptively. Listed here only so "how would you scale
this" has a real answer in an interview, not because it needs building.
