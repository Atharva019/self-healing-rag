# Phase 3 — Critic Loop

## What was built
CriticRAG implements retrieve, generate, critique, reformulate, and give-up nodes. The configured provider's qualitative accept/retry judgment is combined with local NLI entailment when reliable; an unavailable NLI model falls back to lexical scoring without a hard rejection. A hard three-attempt cap routes to refusal and overwrites the candidate answer. The settings default is one attempt.

## Why this design
An LLM grading another LLM has correlated blind spots, so NLI supplies a different signal. The cap is enforced in Python, not trusted to a prompt. build_langgraph_workflow exposes the same cycle as a LangGraph StateGraph.

## Interview question
Q: Why use a graph instead of a chain? A: The critic controls a conditional edge that either ends with an approved answer or routes through reformulation back to retrieval. The external cap guarantees bounded cost.

## Limitation
Reformulation can be linguistically different without retrieving better evidence, so every rewrite is logged for inspection.

## Walkthrough
~~~python
score = nli.score(answer, chunks)
verdict = "accept" if llm_verdict == "accept" and score >= 0.60 else "retry"
if attempt_number >= max_attempts:
    return "give_up"  # code owns the ceiling
~~~
