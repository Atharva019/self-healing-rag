import logging
import json
import queue
import threading
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .ingestion.chunking import recursive_chunks
from .ingestion.loaders import load_document
from .storage.metadata import MetadataStore
from .storage.vector import Embedder, VectorStore
from .rag.clients import AnthropicClient, GroqClient, NLIValidator, OllamaClient
from .rag.workflow import CriticRAG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="Self-Critiquing RAG", version="1.0.0")
_services = None
UI_FILE = Path(__file__).parent / "ui" / "index.html"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    max_attempts: int | None = Field(default=None, ge=1, le=3)
    response_mode: Literal["fast", "balanced", "maximum"] = "balanced"


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(UI_FILE)


def services(settings: Settings | None = None):
    global _services
    if _services is None:
        settings = settings or get_settings()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        embedder = Embedder(settings.embedding_model)
        _services = {
            "settings": settings,
            "metadata": MetadataStore(settings.sqlite_path),
            "vectors": VectorStore(settings.chroma_dir, embedder),
            "client": (
                OllamaClient(settings.ollama_base_url, settings.generator_model, settings.critic_model,
                             settings.ollama_think, settings.ollama_timeout_seconds, settings.context_max_chars)
                if settings.llm_provider.lower() == "ollama" else
                GroqClient(settings.groq_api_key, settings.groq_base_url, settings.generator_model,
                           settings.critic_model)
                if settings.llm_provider.lower() == "groq" else
                AnthropicClient(settings.anthropic_api_key, settings.generator_model, settings.critic_model)
            ),
            "nli": NLIValidator(settings.nli_model),
        }
    return _services


def build_rag(s, progress_callback=None):
    return CriticRAG(s["vectors"], s["client"], s["nli"], top_k=s["settings"].top_k,
                     max_attempts=s["settings"].max_attempts, progress_callback=progress_callback)


def response_from_state(state):
    return {
        "answer": state["generated_answer"],
        "refusal": state.get("refusal", False),
        "retrieved_chunks": state.get("retrieved_chunks", []),
        "retrieval_debug": state.get("retrieval_debug", {"count": 0, "chunks": []}),
        "grounding_score": state.get("grounding_score"),
        "critic_reasoning": state.get("critic_reasoning"),
        "critic_verdict": state.get("critic_verdict"),
        "retry_count": max(0, len(state.get("trace", [])) - 1),
        "attempts": len(state.get("trace", [])),
        "verdict_history": [x["critic_verdict"] for x in state.get("trace", [])],
        "trace": state.get("trace", []),
        "token_usage": state.get("token_usage", {}),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def documents():
    return {"documents": services()["metadata"].list_documents()}


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    s = services()
    record = s["metadata"].get_document(document_id)
    if record is None:
        raise HTTPException(404, "Document not found")
    try:
        # Remove vector chunks first so a storage failure does not leave the
        # metadata claiming that a document was deleted.
        s["vectors"].delete_document(document_id)
        s["metadata"].delete_document(document_id)
        return {"deleted": record}
    except Exception as exc:
        logging.getLogger(__name__).exception("document_delete_failed")
        raise HTTPException(500, f"Document deletion failed: {exc}") from exc


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    s = services()
    content = await file.read()
    if len(content) > s["settings"].max_upload_bytes:
        raise HTTPException(413, f"File exceeds {s['settings'].max_upload_bytes} byte limit")
    try:
        loaded = load_document(content, file.filename or "")
        chunks = recursive_chunks(loaded.text, s["settings"].chunk_size_tokens, s["settings"].chunk_overlap_tokens)
        record = s["metadata"].add_document(loaded.filename, len(chunks))
        s["vectors"].add([c.text for c in chunks], record["document_id"], loaded.filename)
        return {**record, "source_type": loaded.source_type, "chunks": len(chunks)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logging.getLogger(__name__).exception("ingestion_failed")
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc


@app.post("/query")
def query(request: QueryRequest):
    s = services()
    if s["vectors"].collection.count() == 0:
        raise HTTPException(400, "No documents have been ingested yet. Upload a document before querying.")
    rag = CriticRAG(s["vectors"], s["client"], s["nli"], top_k=request.top_k or s["settings"].top_k,
                    max_attempts=request.max_attempts or s["settings"].max_attempts)
    try:
        state = rag.run(request.question, request.max_attempts, fast=request.response_mode == "fast")
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return response_from_state(state)


@app.post("/query/stream")
def query_stream(request: QueryRequest):
    s = services()
    if s["vectors"].collection.count() == 0:
        raise HTTPException(400, "No documents have been ingested yet. Upload a document before querying.")
    events = queue.Queue()

    def publish(event):
        events.put(event)

    def run_query():
        rag = CriticRAG(s["vectors"], s["client"], s["nli"], top_k=request.top_k or s["settings"].top_k,
                        max_attempts=request.max_attempts or s["settings"].max_attempts,
                        progress_callback=publish)
        try:
            state = rag.run(request.question, request.max_attempts, fast=request.response_mode == "fast")
            events.put({"event": "result", "result": response_from_state(state)})
        except Exception as exc:
            logging.getLogger(__name__).exception("stream_query_failed")
            events.put({"event": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=run_query, daemon=True).start()

    def event_stream():
        while True:
            event = events.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
