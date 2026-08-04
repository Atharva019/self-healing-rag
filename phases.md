# Build Phases

Read `architecture.md` and `design.md` before starting any phase. Update
`progress.md` after finishing each phase — do not batch updates at the end.

## Standing rule for every phase (not optional, applies to all phases below)

**At the end of every phase, before moving to the next one, generate a
learning material file**: `docs/learning/phase-N-<name>.md`.

This is a deliverable of the phase, not an afterthought. It exists so Atharva
can explain this project confidently in an interview without re-deriving the
reasoning from code. Each phase's learning doc must include:

1. **What got built this phase**, in plain language — what it does, in 2–4
   sentences, no jargon dump.
2. **Why it was built this way** — the specific decision points from
   `design.md` that applied this phase, restated in the context of what was
   actually implemented (not just copied from design.md).
3. **The interview question this phase answers**, with a model answer.
   Example format: *"Q: Why not just use a simple retrieve-then-generate
   chain? A: [2-3 sentence answer grounded in what was actually built]."*
   Pick the single most likely question an interviewer would ask about this
   phase's work.
4. **One thing that could go wrong / a known limitation** introduced or
   revealed this phase, stated honestly — not hidden, not overstated.
5. **A tiny code walkthrough** — 10-20 lines max, the single most important
   snippet from this phase, with inline comments explaining *why*, not just
   *what*.

Keep each learning doc under ~600 words. It should be readable in the time
it takes to wait for coffee, and dense enough to actually prep from before
an interview. Do not write generic ML/RAG explainers — every learning doc
must be specific to what was actually built this phase, referencing real
file/function names from the code just written.

---

## Phase 1 — Ingestion Pipeline

**Goal**: upload a document, get it chunked, embedded, and stored. No LLM
generation yet.

- [ ] Project structure + FastAPI skeleton
- [ ] Loaders: PDF (`pypdf`), DOCX (`python-docx`), TXT/MD (plain read) —
      normalize all to plain text + source metadata
- [ ] Chunker (recursive splitter, ~500 tokens, ~50 overlap — tunable config,
      not hardcoded)
- [ ] Embedder: sentence-transformers `all-MiniLM-L6-v2`, local
- [ ] ChromaDB storage — **decide and document in `design.md` §8**: one
      collection per doc set, or one collection with metadata filtering
- [ ] SQLite metadata store (filename, ingest timestamp, chunk count, doc id)
- [ ] `POST /ingest` endpoint, working end-to-end
- [ ] Manual sanity check: inspect actual chunks for at least one real
      document, confirm they look reasonable (not mid-sentence splits, not
      losing context)
- [ ] **Generate `docs/learning/phase-1-ingestion.md`**

**Definition of done**: can upload a PDF/TXT/MD/DOCX file and confirm (via
a debug script or Swagger UI) that reasonable chunks exist in ChromaDB with
correct metadata.

---

## Phase 2 — Basic Linear RAG (no critic, no loop)

**Goal**: a correct, boring, linear retrieve → generate → return chain.
This must work before Phase 3 starts — do not skip ahead.

- [ ] `POST /query` endpoint: embed query → retrieve top-k chunks → build
      prompt → generate with Claude → return answer
- [ ] Generator prompt instructs the model to cite which chunk supports
      which claim (this citation habit matters for Phase 3's critic)
- [ ] Manually test against 2-3 documents where the answer is known ahead of
      time, to establish a working baseline
- [ ] Confirm behavior on an out-of-scope question (not yet handled
      gracefully — that's Phase 3 — but note what it currently does, e.g.
      "hallucinates confidently," as the baseline you're about to fix)
- [ ] **Generate `docs/learning/phase-2-linear-rag.md`**

**Definition of done**: a working, unremarkable RAG chain. If asked "what's
special about this," the honest Phase 2 answer is "nothing yet — that's
Phase 3." The learning doc for this phase should say that explicitly; it's
a legitimate checkpoint, not a weakness to hide.

---

## Phase 3 — The Critic Loop (core deliverable)

**Goal**: the actual thesis of the project. Do not rush this phase.

- [ ] Finalize the LangGraph state schema (see `architecture.md` §4.2) —
      record final field list in `design.md` if it differs from the draft
- [ ] Build `retrieve`, `generate` nodes (can reuse Phase 2 logic, now as
      graph nodes instead of a linear function)
- [ ] Build `critique` node:
      - LLM critic call (smaller/cheaper model) — judges grounded vs.
        unsupported claims
      - NLI grounding score — decompose answer into atomic claims, score
        each against retrieved chunks, aggregate
      - Combine both into a single `critic_verdict`
      - **Decide and document in `design.md` §8**: does the LLM critic
        itself ever emit `give_up`, or is `give_up` purely a function of the
        iteration cap?
- [ ] Build `reformulate` node — and log every reformulated query during
      dev to check it's a genuine retrieval-gap fix, not just a rephrase
      (see `design.md` §4)
- [ ] Build `give_up` terminal node — graceful "I don't have enough
      information" response, includes the trace
- [ ] Wire the conditional edge / routing logic, including the **hard
      iteration cap enforced in code** (default 3) — this is a correctness
      requirement, see `security.md` §1
- [ ] Adversarial test: ask a question with NO answer in the uploaded docs.
      Confirm it retries, then gives up gracefully — does NOT hallucinate.
      This is the core demo moment for the whole project. It must work
      reliably, not "usually."
- [ ] Test the accept path too: confirm a well-supported question returns
      correctly on the first attempt without unnecessary retries
- [ ] **Generate `docs/learning/phase-3-critic-loop.md`** — this one matters
      most, spend real effort on it

**Definition of done**: the adversarial test passes reliably (run it several
times, not once), and the accept path doesn't over-retry on easy questions.

---

## Phase 4 — Observability & Polish

**Goal**: make the system's reasoning visible, and make the project
presentable.

- [ ] API response includes full trace: chunks used per attempt, critic
      verdict + reasoning per attempt, grounding score per attempt, total
      retry count, cumulative token/cost estimate if feasible
- [ ] Structured logging so a specific query's full graph execution can be
      reconstructed after the fact
- [ ] README: architecture diagram (can reuse/adapt `architecture.md`),
      design rationale summary, known limitations (pull honestly from
      `design.md` and `security.md`, don't soften them)
- [ ] Confirm `deploy.md` local run instructions are accurate by following
      them on a clean checkout/environment
- [ ] **Generate `docs/learning/phase-4-observability.md`**

**Definition of done**: someone unfamiliar with the code could follow the
README to run it locally, and the trace output alone (without reading code)
explains why any given answer was accepted or refused.

---

## Phase 5 — Optional Polish (only if time allows)

**Goal**: nice-to-haves, not required for the project to be "done."

- [ ] Minimal Streamlit UI (thin client only, per `deploy.md` §4)
- [ ] Docker Compose setup (per `deploy.md` §3)
- [ ] Expand test document set / adversarial question set
- [ ] **Generate `docs/learning/phase-5-polish.md`** (only if this phase is
      actually done — don't generate a learning doc for skipped work)

---

## After all phases

Compile a single `docs/learning/interview-prep-summary.md` that pulls the
"interview question this phase answers" section from every phase's learning
doc into one page — a fast pre-interview refresher without re-reading five
separate files.
