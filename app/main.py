import logging
import json
import queue
import secrets
import time
from collections import OrderedDict, defaultdict, deque
import threading
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .ingestion.chunking import recursive_chunks
from .ingestion.loaders import load_document
from .storage.metadata import MetadataStore
from .storage.vector import Embedder, VectorStore, Retriever, load_ranker
from .storage.qdrant import QdrantStore
from .rag.clients import AnthropicClient, GroqClient, NLIValidator, OllamaClient
from .rag.workflow import CriticRAG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="Self-Critiquing RAG", version="1.0.0")
_services = None
_lock = threading.Lock()
_rates = defaultdict(deque)
_cache = OrderedDict()
logger = logging.getLogger(__name__)
UI_FILE = Path(__file__).parent / "ui" / "index.html"


@app.middleware("http")
async def authenticate(request: Request, call_next):
    path = request.url.path
    if path in ("/", "/health", "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"):
        return await call_next(request)
    settings = get_settings()
    key = request.headers.get("X-API-Key", "")
    user = next((uid for uid, secret in settings.api_keys.items()
                 if secret and secrets.compare_digest(secret.encode(), key.encode())), None)
    if not user:
        return JSONResponse({"detail": "Valid API key required"}, status_code=401)
    request.state.user = user
    if path.rstrip("/") in ("/ingest", "/query", "/query/stream"):
        ingest = path.rstrip("/") == "/ingest"
        limit = settings.ingest_per_minute if ingest else settings.queries_per_minute
        with _lock:
            now = time.monotonic()
            history = _rates[user, ingest]
            while history and history[0] <= now - 60:
                history.popleft()
            if len(history) >= limit:
                return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429)
            history.append(now)
        if "content-length" not in request.headers:
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        length = request.headers["content-length"]
        if len(length) > 12 or not length.isdecimal() or int(length) > (settings.max_upload_bytes if ingest else 0) + 65536:
            return JSONResponse({"detail": "Request too large"}, status_code=413)
    return await call_next(request)


class QueryRequest(BaseModel):
    model_config = {"str_strip_whitespace": True, "extra": "forbid"}
    document_id: str | None = Field(default=None, min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    max_attempts: int | None = Field(default=None, ge=1, le=3)
    response_mode: Literal["fast", "balanced", "maximum"] = "balanced"


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(UI_FILE)


_service_lock = threading.Lock()


def services():
    with _service_lock:
        return _initialize()


def _initialize():
    global _services
    if _services is None:
        settings = get_settings()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        embedder = Embedder(settings.embedding_model)
        _services = {
            "settings": settings,
            "metadata": MetadataStore(settings.sqlite_path),
            "vectors": (QdrantStore(settings.qdrant_url, embedder) if settings.qdrant_url
                        else VectorStore(settings.chroma_dir, embedder)),
            "ranker": load_ranker(settings.reranker_model) if settings.reranker_model else None,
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


def response_from_state(state):
    return {
        "answer": state["generated_answer"],
        "confidence": state.get("confidence"),
        "issue": state.get("issue"),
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
def documents(request: Request):
    return {"documents": services()["metadata"].list_documents(request.state.user)}


@app.delete("/documents/{document_id}")
def delete_document(document_id: str, request: Request):
    s = services()
    user = request.state.user
    record = s["metadata"].get_document(document_id, user)
    if record is None:
        raise HTTPException(404, "Document not found")
    try:
        s["vectors"].delete_document(document_id, user)
        s["metadata"].delete_document(document_id, user)
        with _lock:
            for key in list(_cache):
                if key[0] == user:
                    del _cache[key]
        return {"deleted": record}
    except Exception as exc:
        logger.exception("document_delete_failed")
        raise HTTPException(500, "Document deletion failed") from exc


@app.post("/ingest")
def ingest(request: Request, file: UploadFile = File(...)):
    user = request.state.user
    settings = get_settings()
    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "File exceeds upload limit")
    try:
        loaded = load_document(content, file.filename or "")
        chunks = recursive_chunks(loaded.text, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
        if not chunks:
            raise ValueError("No indexable text")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    s = services()
    try:
        record = s["metadata"].add_document(
            loaded.filename, len(chunks), user,
            lambda doc: s["vectors"].add(chunks, doc, loaded.filename, user),
            lambda doc: s["vectors"].delete_document(doc, user))
    except Exception as exc:
        logger.exception("ingestion_failed")
        raise HTTPException(500, "Ingestion failed") from exc
    return {**record, "source_type": loaded.source_type, "chunks": len(chunks)}


def prepare(query, user):
    s = services()
    documents = s["metadata"].list_documents(user)
    ids = [d["document_id"] for d in documents if query.document_id in (None, d["document_id"])]
    if not ids:
        raise HTTPException(404 if query.document_id else 400, "No matching documents")
    key = (user, tuple(ids), query.model_dump_json())

    def run(publish=None):
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                logger.info('{"event":"query_cache_hit"}')
                return {**_cache[key], "cached": True}
        attempts = query.max_attempts or (3 if query.response_mode == "maximum" else s["settings"].max_attempts)
        rag = CriticRAG(Retriever(s["vectors"], user, ids, s["ranker"]), s["client"], s["nli"],
                        top_k=query.top_k or s["settings"].top_k, max_attempts=attempts,
                        progress_callback=publish)
        result = response_from_state(rag.run(query.question, fast=query.response_mode == "fast"))
        with _lock:
            _cache[key] = result
            if len(_cache) > 32:
                _cache.popitem(last=False)
        return {**result, "cached": False}

    return run


@app.post("/query")
def query(body: QueryRequest, request: Request):
    run = prepare(body, request.state.user)
    try:
        return run()
    except Exception as exc:
        logger.exception("query_failed")
        raise HTTPException(503, "Query failed. Check model and storage availability.") from exc


@app.post("/query/stream")
def query_stream(body: QueryRequest, request: Request):
    run = prepare(body, request.state.user)
    events = queue.Queue()

    def run_query():
        try:
            events.put({"event": "result", "result": run(events.put)})
        except Exception:
            logger.exception("stream_query_failed")
            events.put({"event": "error", "message": "Query failed. Check model and storage availability."})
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
