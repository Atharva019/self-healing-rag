# Interview Prep Summary

- Ingestion: configurable 500/50 windows and source metadata make grounding inspectable.
- Linear RAG: the baseline was built first so later gains can be attributed to the loop.
- Critic loop: a conditional graph cycle retries reformulated retrieval, combines LLM and NLI signals, and is bounded by Python.
- Observability: traces expose chunks, reasoning, verdicts, scores, and rewrites.

Honest limitations: approximate token chunking, imperfect reformulation, shared Claude model family for generator and critic, and no authentication or prompt-injection sanitization in this localhost prototype.
