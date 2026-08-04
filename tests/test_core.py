from app.ingestion.chunking import recursive_chunks
from app.ingestion.loaders import load_document, validate_filename
from app.rag.workflow import CriticRAG


def test_loaders_and_validation():
    assert load_document(b"hello\nworld", "a.md").text == "hello\nworld"
    assert validate_filename("a.PDF") == ".pdf"


def test_chunk_overlap_and_validation():
    chunks = recursive_chunks(" ".join(f"w{i}" for i in range(12)), 5, 2)
    assert len(chunks) == 4
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]


class Retriever:
    def search(self, query, top_k):
        return [{"text": "The project is called Aurora.", "metadata": {"chunk_index": 0}, "distance": 0.1}]


class Client:
    def generate(self, query, chunks):
        return ("Aurora is the project name.", {"output_tokens": 5})
    def critique(self, query, answer, chunks):
        return ({"verdict": "accept", "reasoning": "supported"}, {})


class NLI:
    def score(self, answer, chunks): return 0.9


def test_accept_on_first_attempt():
    state = CriticRAG(Retriever(), Client(), NLI(), max_attempts=3).run("What is the project?")
    assert state["refusal"] is False
    assert state["attempt_number"] == 1
    assert len(state["trace"]) == 1


class RetryClient(Client):
    def critique(self, query, answer, chunks):
        return ({"verdict": "retry", "reasoning": "unsupported"}, {})
    def reformulate(self, query, reasoning):
        return (query + " details", {})


class LowNLI:
    def score(self, answer, chunks): return 0.1


def test_refusal_is_capped_and_does_not_return_answer():
    state = CriticRAG(Retriever(), RetryClient(), LowNLI(), max_attempts=3).run("unknown")
    assert state["refusal"] is True
    assert state["attempt_number"] == 3
    assert len(state["trace"]) == 3
    assert state["generated_answer"].startswith("I don't have enough")


def test_progress_events_and_nli_are_gated_on_critic_verdict():
    events = []

    class CountingNLI:
        calls = 0
        def score(self, answer, chunks):
            self.calls += 1
            return 0.9

    nli = CountingNLI()
    state = CriticRAG(Retriever(), RetryClient(), nli, max_attempts=1,
                      progress_callback=events.append).run("unknown")
    assert state["refusal"] is True
    assert nli.calls == 0
    assert events[0]["event"] == "query_start"
    assert events[-1]["event"] == "query_complete"
