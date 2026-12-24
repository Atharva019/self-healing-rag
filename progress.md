# Progress Log

Update this file at the end of every work session and every phase — not just
at the end of the whole project. This is the single source of truth for
"where are we" across sessions.

## How to update this file

- Check off tasks as they're completed (copy the checklist state from
  `phases.md`, don't just link to it — this file should be readable on its
  own without cross-referencing).
- Add a dated entry under "Session Log" every time work happens, even short
  sessions. A few bullet points is enough.
- If a decision gets made that `design.md` §8 asked for, record it there
  AND note it happened here with the date.
- If something in `phases.md` turns out to be wrong or needs to change
  (e.g. a task is harder than expected, or the state schema changed), note
  it here and update the source doc — don't let this file silently diverge
  from reality.

---

## Current Status

**Phase**: Phase 5 partial — UI and local-performance polish complete
**Last updated**: 2026-09-17

## Phase Checklist Overview

- [x] Phase 1 — Ingestion Pipeline
- [x] Phase 2 — Basic Linear RAG
- [x] Phase 3 — The Critic Loop (core deliverable)
- [x] Phase 4 — Observability & Polish
- [ ] Phase 5 — Optional Polish (UI complete; Docker and expanded adversarial set remain)

## Learning Materials Generated

- [ ] `docs/learning/phase-1-ingestion.md`
- [ ] `docs/learning/phase-2-linear-rag.md`
- [ ] `docs/learning/phase-3-critic-loop.md`
- [ ] `docs/learning/phase-4-observability.md`
- [ ] `docs/learning/phase-5-polish.md` (only if Phase 5 happens)
- [ ] `docs/learning/interview-prep-summary.md` (after all phases)

## Open Decisions (from design.md §8 — resolve during build, record here when resolved)

- [x] ChromaDB collection strategy: one-per-doc-set vs. single-collection
      with metadata filtering — **decide in Phase 1**
- [x] Final chunk size/overlap values — **tune during Phase 1, record here**
- [x] Critic verdict taxonomy: does the LLM critic itself ever emit
      `give_up`, or is that purely the iteration cap's job? — **decide in
      Phase 3**

## Known Issues / Risks (living list, add as discovered)

- Local Ollama inference can be slow on cold model loads. Fast mode now skips
  the LLM critic and NLI validation, performing only retrieval and one
  generation call. Balanced mode performs one grounding check; Maximum mode
  allows retries and full validation.
- If the application still returns the same answer after code changes, the
  FastAPI process must be restarted. Retrieval diagnostics now show retrieved
  count, source, chunk index, distance, character count, and a context
  preview, allowing retrieval failures to be separated from model failures.
- The generation, critic, and reformulation prompts now use explicit
  `<context>` boundaries and instruct the model to summarize and synthesize
  supported facts across chunks instead of requiring verbatim answers.
- The default retrieval window is now 5 chunks (`TOP_K=5`).
- `gemma4:12b` remains the installed/default generator. `qwen3:14b` is the
  recommended optional Ollama upgrade for stronger context synthesis when
  approximately 10 GB of model memory is available:
  `ollama pull qwen3:14b`, then set `GENERATOR_MODEL=qwen3:14b`.
- The grounding validator now loads weights offline-only and falls back once
  without repeated network retries; NLI uses the model's entailment label.
- Groq remains optional because its token-per-minute limits interrupted
  multi-call critic runs.
- The Groq API key previously present in `.env` should be revoked and rotated.

## Session Log

### 2026-08-02
- Implemented ingestion, persistent Chroma/SQLite storage, linear RAG, bounded
  critic loop, traces, API, tests, and learning materials.
- Deliberately skipped Phase 5 UI/Docker polish.

### 2026-08-05
- Added the browser UI for document upload, querying, answer display, and
  critic-trace inspection.
- Switched the default provider to local Ollama: `gemma4:12b` for answers and
  `gemma3:4b` for critique/reformulation.
- Added fast/balanced/maximum-quality modes, context limits, NLI gating, and
  streamed query progress at `/query/stream`.
- Verified the implementation with 5 passing tests.
- Initialized the project as a Git repository.
- Corrected the NLI score mapping (`entailment`, not `neutral`) and added
  tests for the grounding decision and offline fallback behavior.
- Verified the optimized implementation with 6 passing tests.

### 2026-08-06
- Added document management: list uploaded documents in the UI and remove a
  document together with its indexed Chroma chunks and SQLite metadata.
- Added delete-storage tests and verified the implementation with 7 passing
  tests.

### 2026-09-17
- Investigated repeated responses such as “The provided context does not
  contain a rating or evaluation of the resume [0].” The root issue was
  general context/instruction handling, not a resume-specific feature: the
  generator prompt was too strict and context was delivered as unstructured
  plain text.
- Added structured context formatting, explicit synthesis instructions,
  citation requirements, improved critic acceptance of supported summaries,
  and more focused query reformulation.
- Added retrieval diagnostics to API responses and the UI.
- Added explicit `response_mode` values (`fast`, `balanced`, `maximum`). Fast
  mode now avoids the expensive critic/NLI calls.
- Increased the default `TOP_K` from 3 to 5.
- Added regression tests for context formatting, synthesis instructions, fast
  mode, and retrieval diagnostics. Test suite currently passes with 10 tests.
- No model download was forced. Keep `gemma4:12b` for compatibility, or test
  `qwen3:14b` as the higher-quality local generator after installing it.
