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
**Last updated**: 2026-08-05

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

- Local Ollama inference is slow on cold model loads; fast mode defaults to
  one attempt and uses a smaller local critic.
- The grounding validator now loads weights offline-only and falls back once
  without repeated network retries; NLI uses the model's entailment label.
- Groq remains optional because its token-per-minute limits interrupted
  multi-call critic runs.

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
