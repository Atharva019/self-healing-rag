# Design Notes — Rationale & Trade-offs

This doc exists so decisions made while building don't get lost, and so the
learning material generated per phase (see `phases.md`) has real reasoning to
draw from instead of restating the architecture.

## 1. Why LangGraph, and why a cycle specifically

Most RAG portfolio projects are a linear chain: retrieve → generate → return.
That's a pipeline, not a system that can recover from its own mistakes. The
thing worth demonstrating here is a graph with a **conditional edge that
routes back to an earlier node** — the critic's verdict determines whether
the query gets reformulated and retried, not just whether a value gets
post-processed. This is the difference between "I called an LLM after
retrieval" and "I built a system with a feedback loop." Be able to explain
this distinction — it's the answer to "why not just use a simple chain?"

## 2. Why chunking gets real attention, not defaults

Chunking strategy determines most of the ceiling on grounding quality. Bad
chunks (too large → dilutes relevance; too small → loses context; wrong
overlap → splits a claim across two chunks) will produce failures that *look*
like critic bugs but are actually retrieval bugs. When debugging a rejected
answer, always check the retrieved chunks before touching the critic prompt.

## 3. Why two independent grounding signals instead of one

An LLM grading its own (or a sibling model's) output has correlated blind
spots — if Claude systematically misreads a document structure, both
generator and critic can share that failure mode. The NLI-based numeric score
comes from a different model family trained for a narrower task (entailment),
so it fails differently. Combining both is a defensible answer to "how do you
know your critic actually works?" — a single LLM-judges-LLM setup is not.

**Known limitation, state this honestly in interviews**: the generator and
critic are both Claude models. This is a real, acknowledged weak point, not
something to paper over. The NLI signal partially mitigates it but doesn't
eliminate it.

## 4. Why query reformulation is the weakest link

If the reformulated query is just a rephrasing rather than a genuine
retrieval-gap fix, the loop burns an attempt without improving results. This
is the single most likely place the system underperforms. Log every
reformulated query during development and manually sanity-check whether it's
actually different in a way that would retrieve different chunks — not just
different wording of the same request.

## 5. Why the iteration cap is hard-coded, not left to the critic

"Let the critic decide dynamically" is the desired *behavior* (early stopping
when the critic is confident), but it cannot be the only *mechanism* — a
critic prompt is not a safety boundary. The cap is enforced in code
(`attempt_number >= max_attempts`) independent of anything the critic says.
Frame this as: "the critic has discretion to stop early, bounded by a
ceiling enforced outside the LLM's control." See `security.md` for the
failure mode this prevents.

## 6. Why embeddings are local and generation is API-based

Decouples the retrieval pipeline from the LLM vendor. You can iterate on
chunking/retrieval all day without spending API credits, and the retrieval
half of the system isn't locked to Anthropic specifically. This is a real
production pattern (cost isolation + vendor portability), not just a
prototype shortcut — worth stating as such.

## 7. Why build the linear chain before the graph

A cyclical graph is much harder to debug if you don't already know your base
retrieve→generate path works. Isolate failure modes: get plain RAG correct
first (Phase 2), then add the critic and loop on top of a known-good
foundation (Phase 3). If something breaks in Phase 3, you'll know it's the
critic/loop logic, not a pre-existing retrieval bug.

## 8. Open questions to resolve while building (don't leave implicit)

- One ChromaDB collection per document set, or one collection with
  metadata-based filtering? Decide in Phase 1 and record the answer here.
- Exact chunk size/overlap defaults — record final values here once tuned,
  not just "~500 tokens" from the original plan.
- Exact critic verdict taxonomy — is it a 3-way (`accept`/`retry`/`give_up`)
  or does the LLM critic only ever say accept/retry, with `give_up` purely a
  function of the iteration cap? Decide in Phase 3, record here — this
  materially changes how much autonomy the critic actually has, and you
  should be able to state the answer precisely in an interview.

### Resolved for this implementation

- Phase 1 uses one persistent collection with document-id metadata.
- Phase 1 defaults to 500 whitespace-token words and 50-word overlap;
  both values are configurable.
- Phase 3 has an accept/retry-only LLM critic. give_up is code-controlled
  at the hard attempt cap.
- The final state fields are original_query, query, retrieved_chunks,
  generated_answer, critic_verdict, grounding_score, critic_reasoning,
  attempt_number, max_attempts, trace, refusal, and token_usage.
