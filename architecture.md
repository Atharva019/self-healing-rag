# Architecture — Self-Critiquing RAG System

> Current-code note: the API uses the explicit CriticRAG.run loop. The
> LangGraph builder is optional and not used by the routes. The code default
> for MAX_ATTEMPTS is 1; three is the hard maximum. Providers are Ollama,
> Groq, or Anthropic, selected through LLM_PROVIDER.

## 1. What this system is

A Retrieval-Augmented Generation system that does not trust its own first answer.
Standard RAG: retrieve chunks → stuff into prompt → generate → return. This system
adds a **critic step** that checks whether the generated answer is actually
grounded in the retrieved chunks, and a **cyclical retry loop** that reformulates
the query and tries again if the critic isn't satisfied — bounded by a hard
iteration cap, with a graceful refusal ("I don't have enough information") as
the terminal fallback instead of ever returning an ungrounded answer.

The differentiator, and the thing this project exists to demonstrate, is that
the control flow is a **graph with a cycle**, not a linear chain. This is
modeled explicitly in LangGraph as a `StateGraph` with a conditional edge that
can route back to an earlier node.

## 2. Core principles (do not violate these while building)

1. **Never return an answer the critic hasn't approved.** The fallback
   ("I don't have enough information") is not an edge case to handle later —
   it's a first-class terminal node in the graph from day one.
2. **The iteration cap is non-negotiable.** The critic has discretion to stop
   *early*, but there is always a hard ceiling of 3 attempts enforced in code,
   independent of what any prompt says. The current settings default is 1
   attempt. This is a correctness
   requirement, not a nice-to-have — see `security.md` for why.
3. **Two independent grounding signals, not one.** The LLM critic gives a
   qualitative judgment; a local NLI (entailment) model gives an independent
   numeric score. Decisions to retry/accept/give-up use both. Relying solely
   on the LLM to grade its own output is a known weak design and this project
   explicitly avoids it.
4. **Retrieval and generation are vendor-decoupled.** Embeddings run locally
   (sentence-transformers). Only the generator and critic call the Anthropic
   API. This keeps the retrieval pipeline swappable and cheap to iterate on.
5. **Build the linear chain first.** Do not add the graph/loop until
   retrieve → generate → return works correctly end-to-end on its own. See
   `phases.md` — this is enforced by phase ordering, not a suggestion.

## 3. System diagram

```
[User] → [FastAPI: POST /ingest]
              ↓
     [Loader: PDF/TXT/MD/DOCX] → [Chunker] → [Embedder (MiniLM, local)] → [ChromaDB]

[User] → [FastAPI: POST /query]
              ↓
        ┌───────────────────────────────────────────────┐
        │              LangGraph StateGraph                │
        │                                                   │
        │   [retrieve] ──→ [generate] ──→ [critique]        │
        │       ↑                              │             │
        │       │           route by verdict     │             │
        │       │        ┌──────┴───────┐       │             │
        │       └────────┤ reformulate  │       │             │
        │      (if retry)│    query     │       │             │
        │                └──────────────┘       │             │
        │                       │                 │             │
        │   verdict: accept ────┘   verdict: give_up (cap hit  │
        │        │                   OR critic terminates)      │
        │        ↓                        ↓                     │
        │  [final answer]      ["I don't have enough info"]     │
        └───────────────────────────────────────────────┘
              ↓
     [Response: answer + chunks used + grounding score
                + critic verdicts per attempt + retry count]
```

## 4. Components

### 4.1 Ingestion pipeline
- **Loaders**: `pypdf` (PDF), `python-docx` (DOCX), plain file read (TXT/MD).
  Each loader normalizes to plain text + source metadata (filename, page/section
  if available).
- **Chunker**: recursive character/token splitter. Start at ~500 tokens with
  ~50-token overlap. This is a tunable parameter, not a constant — expose it
  in config, because chunking quality drives grounding quality more than
  almost anything else in this system (see `design.md` §2).
- **Embedder**: `sentence-transformers`, model `all-MiniLM-L6-v2`, run locally.
  No API cost, no network dependency for this step.
- **Vector store**: ChromaDB, embedded/local mode. One collection per uploaded
  document set (or a single collection with document-id metadata filtering —
  decide in Phase 1, document the choice).
- **Metadata store**: SQLite. Tracks filename, ingest timestamp, chunk count,
  document id. Not Postgres — no need at this scale.

### 4.2 Critic workflow (optional LangGraph representation)

**State schema** (conceptual — finalize exact fields in Phase 3):
- `query: str` — current query (may differ from original after reformulation)
- `original_query: str` — preserved for the final response
- `retrieved_chunks: list[Chunk]`
- `generated_answer: str`
- `critic_verdict: Literal["accept", "retry", "give_up"]`
- `grounding_score: float` — NLI-based numeric score
- `critic_reasoning: str` — LLM critic's explanation (for the trace)
- `attempt_number: int`
- `max_attempts: int` — hard cap, set at graph invocation
- `trace: list[dict]` — full history of every attempt, for the API response

**Nodes**:
- `retrieve` — vector search against ChromaDB using current `query`
- `generate` — Claude (generator model) produces an answer from
  `retrieved_chunks`, instructed to cite which chunk supports which claim
- `critique` — two sub-steps, both run every time:
  1. LLM critic (Claude, smaller/cheaper model) judges: is this answer
     supported by the chunks, or does it contain unsupported claims?
  2. NLI scorer: decompose `generated_answer` into atomic claims, score each
     against `retrieved_chunks` for entailment, aggregate into
     `grounding_score`
  Combine both signals into `critic_verdict`.
- `reformulate` — LLM rewrites `query` based on why the previous attempt
  failed (e.g., "the chunks didn't cover X, try retrieving for Y instead").
  Log the reformulated query every time during development — this is the
  most likely weak link (see `design.md` §4).
- `give_up` — terminal node, produces the "I don't have enough information"
  response, includes the trace so the user can see why.

**Conditional edge logic** (after `critique`):
- `attempt_number >= max_attempts` → `give_up`, regardless of verdict
- else if `critic_verdict == "accept"` → end, return `generated_answer`
- else if `critic_verdict == "retry"` → `reformulate` → back to `retrieve`
- else if `critic_verdict == "give_up"` (critic itself terminates early) →
  `give_up`

### 4.3 API layer
- **FastAPI**, two endpoints:
  - `POST /ingest` — accepts file upload(s), runs ingestion pipeline
  - `POST /query` — accepts a question, runs the LangGraph workflow, returns
    final answer + full trace
- No auth in the prototype. No frontend in Phase 1–3 — drive everything via
  FastAPI's `/docs` (Swagger UI). A minimal Streamlit UI is optional Phase 5+
  polish, not core to the deliverable.

## 5. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Orchestration | LangGraph | The core thesis of the project |
| Generator LLM | Claude (larger model) | Anthropic API |
| Critic LLM | Claude (smaller/cheaper model) | Runs every loop iteration — cost matters |
| Grounding scorer | Local NLI cross-encoder (HuggingFace) | Independent of the LLM critic |
| Embeddings | sentence-transformers, `all-MiniLM-L6-v2` | Local, free |
| Vector store | ChromaDB | Embedded, zero infra |
| Metadata store | SQLite | Lightweight |
| Backend | FastAPI | Async-friendly |
| Doc parsing | `pypdf`, `python-docx`, plain read | Standard, lightweight |

## 6. What "done" looks like for the prototype

- You can upload a PDF/TXT/MD/DOCX and query it.
- Asking something answerable from the docs returns a grounded answer with a
  visible trace (chunks used, grounding score, attempt count).
- Asking something NOT in the docs — after retrying — returns the graceful
  refusal, not a hallucination. This is the demo moment. It must work
  reliably before this project is considered done.
