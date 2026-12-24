import logging
import time
from typing import Any, Callable, TypedDict

logger = logging.getLogger("self_healing_rag")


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


class CriticRAG:
    def __init__(self, retriever: Any, client: Any, nli: Any, top_k: int = 5, max_attempts: int = 3,
                 reformulator: Callable[[str, str], tuple[str, dict]] | None = None,
                 progress_callback: Callable[[dict], None] | None = None):
        self.retriever, self.client, self.nli = retriever, client, nli
        self.top_k, self.max_attempts, self.reformulator = top_k, min(max(1, max_attempts), 3), reformulator
        self.progress_callback = progress_callback

    def _emit(self, event: str, **data: Any) -> None:
        if self.progress_callback:
            try:
                self.progress_callback({"event": event, "time": time.time(), **data})
            except Exception:
                logger.debug("progress_callback_failed", exc_info=True)

    def retrieve(self, state: RAGState) -> dict:
        self._emit("retrieve_start", attempt=state["attempt_number"], query=state["query"])
        started = time.perf_counter()
        chunks = self.retriever.search(state["query"], self.top_k)
        self._emit("retrieve_complete", attempt=state["attempt_number"], chunks=len(chunks), duration=time.perf_counter() - started)
        debug_chunks = [{
            "citation": f"[{i}]",
            "filename": chunk.get("metadata", {}).get("filename"),
            "chunk_index": chunk.get("metadata", {}).get("chunk_index", i),
            "distance": chunk.get("distance"),
            "characters": len(chunk.get("text", "")),
            "preview": chunk.get("text", "")[:240],
        } for i, chunk in enumerate(chunks)]
        return {"retrieved_chunks": chunks, "retrieval_debug": {"count": len(chunks), "chunks": debug_chunks}}

    def generate(self, state: RAGState) -> dict:
        self._emit("generate_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        answer, usage = self.client.generate(state["query"], state.get("retrieved_chunks", []))
        self._emit("generate_complete", attempt=state["attempt_number"], duration=time.perf_counter() - started)
        return {"generated_answer": answer, "token_usage": _merge_usage(state.get("token_usage"), usage)}

    def critique(self, state: RAGState) -> dict:
        self._emit("critique_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        llm, usage = self.client.critique(state["query"], state["generated_answer"], state.get("retrieved_chunks", []))
        score = float(self.nli.score(state["generated_answer"], state.get("retrieved_chunks", []))) if llm.get("verdict") == "accept" else 0.0
        nli_reliable = getattr(self.nli, "reliable", True)
        # If the optional NLI weights are unavailable, do not turn the
        # lexical fallback into a false hard rejection. The LLM critic remains
        # the primary grounding decision and the fallback score stays visible.
        verdict = "accept" if llm.get("verdict") == "accept" and (score >= 0.60 or not nli_reliable) else "retry"
        self._emit("critique_complete", attempt=state["attempt_number"], verdict=verdict,
                   grounding_score=score, duration=time.perf_counter() - started)
        entry = {"attempt": state["attempt_number"], "query": state["query"],
                 "chunks": state.get("retrieved_chunks", []), "answer": state["generated_answer"],
                 "critic_verdict": verdict, "critic_reasoning": llm.get("reasoning", ""),
                 "grounding_score": score, "token_usage": usage}
        logger.info("query_attempt", extra={"query": state["original_query"], **entry})
        return {"critic_verdict": verdict, "grounding_score": score, "critic_reasoning": llm.get("reasoning", ""),
                "trace": state.get("trace", []) + [entry],
                "token_usage": _merge_usage(state.get("token_usage"), usage)}

    def reformulate(self, state: RAGState) -> dict:
        self._emit("reformulate_start", attempt=state["attempt_number"])
        started = time.perf_counter()
        if self.reformulator:
            query, usage = self.reformulator(state["query"], state.get("critic_reasoning", ""))
        else:
            query, usage = self.client.reformulate(state["query"], state.get("critic_reasoning", ""))
        logger.info("query_reformulated", extra={"original_query": state["original_query"], "query": query, "attempt": state["attempt_number"]})
        self._emit("reformulate_complete", attempt=state["attempt_number"], duration=time.perf_counter() - started)
        return {"query": query, "attempt_number": state["attempt_number"] + 1,
                "token_usage": _merge_usage(state.get("token_usage"), usage)}

    def give_up(self, state: RAGState) -> dict:
        self._emit("give_up", attempt=state["attempt_number"])
        return {"generated_answer": "I don't have enough information in the uploaded documents to answer that reliably.", "refusal": True}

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
            state.update(self.retrieve(state)); state.update(self.generate(state))
            if fast:
                state["critic_verdict"] = "skipped"
                state["critic_reasoning"] = "Fast mode returned after generation without LLM/NLI validation."
                state["trace"] = state.get("trace", []) + [{
                    "attempt": state["attempt_number"],
                    "query": state["query"],
                    "chunks": state.get("retrieved_chunks", []),
                    "answer": state["generated_answer"],
                    "critic_verdict": "skipped",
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
                state.update(self.give_up(state)); self._emit("query_complete", attempts=len(state["trace"]), verdict="refusal"); return state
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
