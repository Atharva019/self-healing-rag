import json
import logging
import re
import time
from typing import Any, Callable, TypedDict

from .bounds import comparison, conflicts, direct_rule
from .clients import evidence_text

logger = logging.getLogger("self_healing_rag")
REFUSAL = "I don't have enough information in the uploaded documents to answer that reliably."


def _merge_usage(previous: dict | None, current: dict | None) -> dict:
    total = dict(previous or {})
    for key in ("input_tokens", "output_tokens"):
        total[key] = int(total.get(key, 0)) + int((current or {}).get(key, 0))
    if current and current.get("model"):
        total["models"] = sorted(set(total.get("models", [])) | {current["model"]})
    return total


class RAGState(TypedDict, total=False):
    original_query: str
    query: str
    retrieved_chunks: list[dict]
    evidence: list[dict]
    extractive: bool
    generated_answer: str
    critic_verdict: str
    grounding_score: float
    critic_reasoning: str
    attempt_number: int
    max_attempts: int
    trace: list[dict]
    refusal: bool
    token_usage: dict
    retrieval_debug: dict
    confidence: float | None
    issue: str


class CriticRAG:
    def __init__(self, retriever: Any, client: Any, nli: Any, top_k: int = 5, max_attempts: int = 3,
                 reformulator: Callable[[str, str], tuple[str, dict]] | None = None,
                 progress_callback: Callable[[dict], None] | None = None):
        self.retriever, self.client, self.nli = retriever, client, nli
        self.top_k, self.max_attempts, self.reformulator = top_k, min(max(1, max_attempts), 3), reformulator
        self.progress_callback = progress_callback
        self.timings = {}

    def _emit(self, event: str, **data: Any) -> None:
        if event != "draft_token":
            if "duration" in data:
                self.timings[event.removesuffix("_complete")] = round(data["duration"], 4)
            logger.info(json.dumps({"event": event, **{k: v for k, v in data.items() if k != "query"}}))
        if self.progress_callback:
            try:
                self.progress_callback({"event": event, "time": time.time(), **data})
            except Exception:
                logger.debug("progress_callback_failed", exc_info=True)

    def retrieve(self, state: RAGState) -> dict:
        self.timings.clear()
        self._emit("retrieve_start", attempt=state["attempt_number"], query=state["query"])
        started = time.perf_counter()
        chunks = self.retriever.search(state["query"], self.top_k)
        match = comparison(state["original_query"], chunks)
        if match:
            index, clause, checks = match
            source = chunks.pop(index)
            chunks.insert(0, {**source, "matched_clause": clause, "comparisons": checks})
        self._emit("retrieve_complete", attempt=state["attempt_number"], chunks=len(chunks), duration=time.perf_counter() - started)
        debug_chunks = [{
            "citation": f"[{i}]",
            "filename": chunk.get("metadata", {}).get("filename"),
            "chunk_index": chunk.get("metadata", {}).get("chunk_index", i),
            "distance": chunk.get("distance"),
            "relevance": chunk.get("relevance"),
            "page": chunk.get("metadata", {}).get("page"),
            "heading": chunk.get("metadata", {}).get("heading"),
            "section_id": chunk.get("metadata", {}).get("section_id"),
            "characters": len(chunk.get("text", "")),
            "preview": chunk.get("text", "")[:240],
        } for i, chunk in enumerate(chunks)]
        return {"retrieved_chunks": chunks, "retrieval_debug": {"count": len(chunks), "chunks": debug_chunks}}

    def _excerpt(self, question, chunks):
        """Offer a verbatim candidate when a paraphrase failed validation."""
        ranker = getattr(self.retriever, "ranker", None)
        if not ranker:
            return None
        passages = []
        for i, chunk in enumerate(chunks):
            for line in evidence_text(chunk["text"]).splitlines():
                parts = [line] if line.startswith("- ") else re.split(r"(?<=[.!?])\s+", line)
                # A nearby qualifier can complete a direct policy answer.
                options = parts + [" ".join(parts[j:j + 2]) for j in range(len(parts) - 1)]
                passages.extend((i, part) for part in options if 20 <= len(part) <= 600
                                and "[instruction removed]" not in part and not re.search(r"\[\d+\]", part))
        if not passages:
            return None
        scores = ranker.predict([(question, text) for _, text in passages], show_progress_bar=False)
        best = max(range(len(scores)), key=scores.__getitem__)
        if scores[best] < 0.8:
            return None
        # Prefer the complete neighboring rule when the reranker considers
        # both passages essentially equally relevant.
        top = [j for j in range(len(scores)) if scores[j] >= scores[best] - .02]
        best = max(top, key=lambda j: len(passages[j][1]))
        i, text = passages[best]
        return f"{text.removeprefix('- ')} [{i}]"

    def _repair_citation(self, previous, chunks):
        """Retain a complete draft when another retrieved source strongly entails it."""
        if not getattr(self.nli, "reliable", True):
            return None
        answer = re.sub(r"\s*\[\d+\]", "", previous["answer"]).strip()
        scored = [(self.nli.score(answer, [chunk]), i) for i, chunk in enumerate(chunks)]
        if not scored or not getattr(self.nli, "reliable", True):
            return None
        score, i = max(scored)
        return f"{answer} [{i}]" if score >= .90 else None

    def generate(self, state: RAGState) -> dict:
        self._emit("generate_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        question = state["original_query"]
        if state.get("issue"):
            question += f"\nPrevious draft feedback ({state['issue']}): {state['critic_reasoning']}. Recheck the evidence and answer the original question."
            if state["trace"][-1]["llm_supported"]:
                question += "\nRewrite the previous draft as concise, individually cited facts without dropping requested details."
        def draft(text):
            self._emit("draft_token", attempt=state["attempt_number"], text=text)

        generate = self.client.generate
        # Reduce distraction and prompt latency, expanding to the full shortlist on retries.
        evidence = state["retrieved_chunks"]
        original = state["original_query"]
        compound = re.search(r"\band\s+(?:what|how|when|where|who|which|is|are|does|do|can|should|must|will|would|whether|if)\b",
                             original, re.I)
        precedence = re.search(r"\b(?:which rule|override[sd]?|supersede[sd]?|contract terms|conflicting polic(?:y|ies))\b", original, re.I)
        if evidence and "relevance" in evidence[0] and state["attempt_number"] < 3 and not (compound or precedence):
            evidence = evidence[:state["attempt_number"] + 1]
        excerpt = direct_rule(original, evidence[0]) if evidence and state["attempt_number"] == 1 and not (compound or precedence) else None
        if state["attempt_number"] == 2 and evidence:
            clause = evidence[0].get("matched_clause")
            candidate = direct_rule(original, evidence[0]) if clause and not (compound or precedence) else None
            if candidate and candidate != state["trace"][-1]["answer"]:
                excerpt = candidate
            elif not clause and state["trace"][-1]["llm_supported"]:
                excerpt = self._repair_citation(state["trace"][-1], evidence)
            if not excerpt and not clause and not (compound or precedence) and state.get("issue") != "missing_info":
                excerpt = self._excerpt(original, evidence)
        if excerpt:
            answer, usage = excerpt, {}
            draft(answer)
        elif self.progress_callback and getattr(self.client, "streaming", False):
            answer, usage = generate(question, evidence, on_token=draft)
        else:
            answer, usage = generate(question, evidence)
        if len(evidence) == 1 and not re.search(r"\[\d+\]", answer) and "INSUFFICIENT" not in answer.upper():
            answer = f"{answer.strip()} [0]"
        self._emit("generate_complete", attempt=state["attempt_number"], usage=usage,
                   duration=time.perf_counter() - started)
        return {"generated_answer": answer, "evidence": evidence, "extractive": bool(excerpt), "token_usage": _merge_usage(state.get("token_usage"), usage)}

    def critique(self, state: RAGState) -> dict:
        self._emit("critique_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        chunks, answer = state["evidence"], state["generated_answer"]
        llm, usage = self.client.critique(state["original_query"], answer, chunks)
        ids = {int(i) for i in re.findall(r"\[(\d{1,6})\]", answer)}
        conflict = conflicts(state["original_query"], answer, chunks)
        supported = bool(not conflict and llm.get("verdict") == "accept" and ids and max(ids) < len(chunks)
                         and not answer.strip().upper().startswith("INSUFFICIENT"))
        self._emit("critic_verdict", attempt=state["attempt_number"], verdict="accept" if supported else "retry")
        issue = llm.get("issue")
        reason = str(llm.get("reasoning", ""))[:500]
        score = 0.0
        verdict = "retry"
        if answer.strip().upper().startswith("INSUFFICIENT"):
            issue, reason = "missing_info", "No direct evidence in the retrieved text."
        elif not ids or max(ids) >= len(chunks):
            issue, reason = "wrong_citation", "Cite the supporting document with a valid [number]."
        elif conflict:
            issue, reason = "unsupported_claim", "The decision or numeric claim conflicts with the calculated rule."
        elif llm.get("verdict") == "accept":
            score = float(self.nli.score(answer, [chunks[i] for i in sorted(ids)]))
            if score >= 0.60 or not getattr(self.nli, "reliable", True):
                verdict, issue = "accept", "none"
            else:
                issue, reason = "unsupported_claim", "Cited text did not entail the answer. Seek direct evidence."
        elif issue not in ("wrong_citation", "missing_info", "unsupported_claim"):
            issue = "unsupported_claim"
        reliable = getattr(self.nli, "reliable", True)
        confidence = (round((1 + score) / 2, 4) if reliable else None) if verdict == "accept" else 0.0
        self._emit("critique_complete", attempt=state["attempt_number"], verdict=verdict, issue=issue,
                   grounding_score=score, usage=usage, duration=time.perf_counter() - started)
        result = dict(critic_verdict=verdict, grounding_score=score, critic_reasoning=reason,
                      confidence=confidence, issue=issue)
        total = _merge_usage(state.get("token_usage"), usage)
        entry = dict(llm_supported=supported, extractive=state["extractive"], attempt=state["attempt_number"], query=state["query"], chunks=chunks,
                     answer=answer, token_usage=total, timings=dict(self.timings), **result)
        return {**result, "trace": state.get("trace", []) + [entry], "token_usage": total}

    def reformulate(self, state: RAGState) -> dict:
        self._emit("reformulate_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        reformulate = self.reformulator or self.client.reformulate
        original = state["original_query"]
        try:
            rewrite, usage = reformulate(original, f"{state['issue']}: {state['critic_reasoning']}")
        except RuntimeError:
            logger.warning("Query reformulation failed. Retaining the original query.")
            rewrite, usage = "", {}
        query = original
        if rewrite.strip() and rewrite.strip() != original:
            query += "\n" + rewrite.strip()[:500]
        self._emit("reformulate_complete", attempt=state["attempt_number"], usage=usage,
                   duration=time.perf_counter() - started)
        state["trace"][-1]["timings"]["reformulate"] = self.timings["reformulate"]
        return {"query": query, "attempt_number": state["attempt_number"] + 1,
                "token_usage": _merge_usage(state.get("token_usage"), usage)}

    def give_up(self, state: RAGState) -> dict:
        self._emit("give_up", attempt=state["attempt_number"])
        return {"generated_answer": REFUSAL, "refusal": True}

    def route(self, state: RAGState) -> str:
        if state.get("critic_verdict") == "accept":
            return "done"
        if state["attempt_number"] >= state["max_attempts"]:
            return "give_up"
        return "reformulate"

    def run(self, query: str, max_attempts: int | None = None, fast: bool = False) -> RAGState:
        state: RAGState = {"original_query": query, "query": query, "attempt_number": 1,
                           "max_attempts": min(max(1, max_attempts or self.max_attempts), 3),
                           "trace": [], "refusal": False}
        self._emit("query_start", query=query, max_attempts=state["max_attempts"])
        while True:
            state.update(self.retrieve(state))
            state.update(self.generate(state))
            if fast:
                if state["generated_answer"].strip().upper().startswith("INSUFFICIENT"):
                    state.update(self.give_up(state))
                state["critic_verdict"] = "skipped"
                state["critic_reasoning"] = "Fast mode returned after generation without LLM/NLI validation."
                state["trace"] = state.get("trace", []) + [{
                    "attempt": state["attempt_number"],
                    "query": state["query"],
                    "chunks": state.get("retrieved_chunks", []),
                    "answer": state["generated_answer"],
                    "critic_verdict": "skipped",
                    "timings": dict(self.timings),
                    "critic_reasoning": state["critic_reasoning"],
                    "grounding_score": None,
                    "token_usage": state.get("token_usage", {}),
                }]
                self._emit("query_complete", attempts=1, verdict="fast")
                return state
            state.update(self.critique(state))
            route = self.route(state)
            if route == "done":
                self._emit("query_complete", attempts=len(state["trace"]), verdict=state.get("critic_verdict"))
                return state
            if route == "give_up":
                state.update(self.give_up(state))
                self._emit("query_complete", attempts=len(state["trace"]), verdict="refusal")
                return state
            state.update(self.reformulate(state))


def build_langgraph_workflow(rag: CriticRAG):
    from langgraph.graph import END, StateGraph
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", rag.retrieve); graph.add_node("generate", rag.generate)
    graph.add_node("critique", rag.critique); graph.add_node("reformulate", rag.reformulate); graph.add_node("give_up", rag.give_up)
    graph.set_entry_point("retrieve"); graph.add_edge("retrieve", "generate"); graph.add_edge("generate", "critique")
    graph.add_conditional_edges("critique", rag.route, {"done": END, "reformulate": "reformulate", "give_up": "give_up"})
    graph.add_edge("reformulate", "retrieve"); graph.add_edge("give_up", END)
    return graph.compile()
