# Phase 2 — Linear RAG

## What was built
The query path embeds a question, retrieves top-k Chroma chunks, and asks the configured provider (Ollama, Groq, or Anthropic) to answer only from those chunks with [n] citations. The generation function is reused by the later retry loop.

## Why this design
The generator is API-based while embeddings remain local, separating retrieval iteration from API spend. Building this boring path first isolates defects before retry logic.

## Interview question
Q: What is special about Phase 2? A: Nothing yet. It is deliberately a standard retrieve-then-generate baseline, which lets later improvements be attributed to the critic loop.

## Limitation
Without the critic, an out-of-scope question can still produce a confident answer.

## Walkthrough
~~~python
context = "\n\n".join(f"[{i}] {chunk['text']}"
                      for i, chunk in enumerate(chunks))
prompt = "Answer using only the context and cite chunk numbers."
~~~
