# Phase 4 — Observability

## What was built
Every attempt records its query, chunks, answer, verdict, reasoning, NLI score, and token usage. API responses include the complete trace, verdict history, attempts, retry count, and refusal status. Structured query_attempt and query_reformulated logs make execution reconstructable.

## Why this design
A refusal is only useful when a developer can explain it. The trace is part of the response, while logs retain enough detail for repeated-failure investigation. README and deployment instructions document model downloads and limitations.

## Interview question
Q: How would you debug a rejected answer? A: Inspect chunks and reformulated query first, then compare critic reasoning with NLI score. This separates retrieval, generation, and signal-disagreement failures.

## Limitation
Token usage is reported when Anthropic supplies it, but exact dollar cost is not hard-coded because pricing changes by model.

## Walkthrough
~~~python
entry = {"attempt": state["attempt_number"],
         "query": state["query"],
         "critic_verdict": verdict,
         "grounding_score": score}
state["trace"] = state.get("trace", []) + [entry]
logger.info("query_attempt", extra=entry)
~~~
