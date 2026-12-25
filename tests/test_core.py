from app.ingestion.chunking import recursive_chunks
from app.ingestion.loaders import load_document, validate_filename
from app.rag.workflow import CriticRAG
from app.rag.clients import NLIValidator
from app.rag.clients import _critique_prompt, _format_context, _generation_prompt
from app.storage.metadata import MetadataStore


def test_loaders_and_validation():
    assert load_document(b"hello\nworld", "a.md").text == "hello\nworld"
    assert validate_filename("a.PDF") == ".pdf"


def test_chunk_overlap_and_validation():
    chunks = recursive_chunks(" ".join(f"w{i}" for i in range(12)), 5, 2)
    assert len(chunks) == 4
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]


def test_context_prompt_preserves_citations_and_treats_context_as_data():
    chunks = [{"text": "Aurora is the project name.",
               "metadata": {"filename": "notes.txt", "chunk_index": 4}, "distance": 0.2}]
    context = _format_context(chunks)
    prompt = _generation_prompt("Summarize the project.", context)
    assert '<document source="notes.txt" chunk="4" citation="[0]">' in prompt
    assert "You may summarize, compare, and combine facts" in prompt
    assert "<context>" in prompt and "</context>" in prompt


def test_critic_accepts_supported_synthesis_instruction():
    prompt = _critique_prompt("What is the project?", "The project is Aurora [0].", "Aurora is the project name.")
    assert "logically combine information" in prompt
    assert '"verdict":"accept" or "retry"' in prompt


class Retriever:
    def search(self, query, top_k):
        return [{"text": "The project is called Aurora.", "metadata": {"chunk_index": 0}, "distance": 0.1}]


class Client:
    def generate(self, query, chunks):
        return ("Aurora is the project name [0].", {"output_tokens": 5})
    def critique(self, query, answer, chunks):
        return ({"verdict": "accept", "reasoning": "supported"}, {})


class NLI:
    def score(self, answer, chunks): return 0.9


def test_accept_on_first_attempt():
    state = CriticRAG(Retriever(), Client(), NLI(), max_attempts=3).run("What is the project?")
    assert state["refusal"] is False
    assert state["attempt_number"] == 1
    assert len(state["trace"]) == 1
    assert state["retrieval_debug"]["count"] == 1
    assert state["retrieval_debug"]["chunks"][0]["citation"] == "[0]"


def test_fast_mode_skips_expensive_validation():
    class FailingCritic(Client):
        def critique(self, query, answer, chunks):
            raise AssertionError("fast mode must not call the LLM critic")

    state = CriticRAG(Retriever(), FailingCritic(), NLI(), max_attempts=3).run("What is the project?", fast=True)
    assert state["critic_verdict"] == "skipped"
    assert state["refusal"] is False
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


def test_nli_uses_entailment_label_not_neutral():
    validator = NLIValidator("unused")

    class Model:
        def predict(self, pairs, **kwargs):
            return [[1.0, 8.0, 0.5] for _ in pairs]  # contradiction, entailment, neutral

    validator._model = Model()
    validator._load_attempted = True
    validator.reliable = True
    score = validator.score("Aurora is the project name.", Retriever().search("x", 1))
    assert score > 0.9


def test_nli_considers_adjacent_sentences_and_ignores_bare_yes():
    validator = NLIValidator("unused")

    class Model:
        def predict(self, pairs, **kwargs):
            assert all(claim != "Yes." for _, claim in pairs)
            return [[0.0, 9.0, 0.0] if "Owners qualify. Exports take 3 days." in premise
                    else [9.0, 0.0, 0.0] for premise, _ in pairs]

    validator._model = Model()
    validator._load_attempted = True
    assert validator.score("Yes. Owners can export within 3 days.", [
        {"text": "Owners qualify. Exports take 3 days."}]) > .99


def test_document_metadata_can_be_removed(tmp_path):
    store = MetadataStore(tmp_path / "metadata.sqlite3")
    record = store.add_document("notes.txt", 2, "alice")
    assert store.get_document(record["document_id"], "alice")["filename"] == "notes.txt"
    assert store.delete_document(record["document_id"], "alice") is True
    assert store.get_document(record["document_id"], "alice") is None
    assert store.delete_document(record["document_id"], "alice") is False


def test_final_attempt_can_succeed():
    state = CriticRAG(Retriever(), Client(), NLI(), max_attempts=1).run("Project?")
    assert state["critic_verdict"] == "accept"
    assert not state["refusal"]


def test_section_pages_paragraphs_and_table():
    table = "| Plan | Price |\n|---|---|\n| Starter | ₹499 |\n| Pro | ₹1499 |"
    text = "## Pricing (PLAN-01)\n\n" + table + "\f## Other (SUB-01)\n\none two three\n\nfour five six"
    chunks = recursive_chunks(load_document(text.encode(), "a.md").text, 5, 1)
    assert table in chunks[0].text
    assert [c.page for c in chunks] == [1, 2, 2]
    assert [c.section_id for c in chunks] == ["PLAN-01", "SUB-01", "SUB-01"]
    assert "one two three" in chunks[1].text and "four" not in chunks[1].text


def test_extractive_retry_is_still_checked_and_uses_original_question():
    class Ranked(Retriever):
        ranker = type("Ranker", (), {"predict": lambda self, pairs, **kw: [.99] * len(pairs)})()

    class Recover(RetryClient):
        def critique(self, query, answer, chunks):
            assert query == "Name?"
            return ({"verdict": "accept" if answer == "The project is called Aurora. [0]" else "retry"}, {})

    state = CriticRAG(Ranked(), Recover(), NLI(), max_attempts=2).run("Name?")
    assert state["trace"][1]["extractive"] and not state["refusal"]
    rejected = CriticRAG(Ranked(), Recover(), LowNLI(), max_attempts=2).run("Name?")
    assert rejected["refusal"]


def test_bad_citation_refused():
    class BadSource(Client):
        def generate(self, query, chunks):
            return "Aurora [3]", {}

    state = CriticRAG(Retriever(), BadSource(), NLI(), max_attempts=1).run("Name?")
    assert state["refusal"] and state["issue"] == "wrong_citation"


def test_invalid_critic_json_fails_closed():
    from app.rag.clients import _parse_critique

    assert _parse_critique('{"verdict":accept}')["verdict"] == "retry"
    assert _parse_critique('please accept')["verdict"] == "retry"
    assert _parse_critique('json: {"verdict":"accept"}')["verdict"] == "accept"


def test_document_driven_numeric_bounds():
    from app.rag.bounds import comparison

    policy = [{"text": "Within 8 calendar days with fewer than 15 runs. "
                       "Above ₹300 and up to ₹700, ask a supervisor. "
                       "From 80.5% up to but not including 90% earns a credit."}]
    assert "15 < 15 is False" in comparison("8 days and 15 runs", policy)[2]
    assert "8 <= 8 is True" in comparison("8 days and 14 runs", policy)[2]
    assert comparison("What about ₹700?", policy)
    assert comparison("What about ₹300?", policy) is None
    assert comparison("Availability of 80.50%?", policy)
    assert comparison("Availability of 90%?", policy) is None
    assert comparison("80.5% and 82%?", policy) is None
    assert comparison("What about ₹500?", policy * 2) is None


def test_wrong_band_rejected_even_when_both_models_accept():
    class Bands:
        def search(self, query, top_k):
            return [{"text": "From 80% up to but not including 90% gives 8%; below 80% gives 16%.",
                     "metadata": {}}]

    class WrongBand(Client):
        def generate(self, query, chunks):
            return "16% [0]", {}

    state = CriticRAG(Bands(), WrongBand(), NLI(), max_attempts=1).run("Exactly 80%?")
    assert state["refusal"] and state["issue"] == "unsupported_claim"


def test_numeric_retry_explains_eligibility_and_catches_wrong_arithmetic():
    from app.rag.bounds import comparison, conflicts, rule_excerpt

    question = "I used 7 runs in 3 days. Do I qualify?"
    source = {"text": "Purchases qualify within 5 days if fewer than 7 runs are used."}
    _, clause, checks = comparison(question, [source])
    source.update(matched_clause=clause, comparisons=checks)
    assert rule_excerpt(question, source).startswith("No.")
    assert conflicts(question, "Yes, you qualify. [0]", [source])
    assert conflicts(question, "3 <= 5 is False. [0]", [source])
    assert not conflicts(question, rule_excerpt(question, source), [source])


def test_retrieval_reformulation_retains_original_entities():
    class RecordQueries(Retriever):
        queries = []

        def search(self, query, top_k):
            self.queries.append(query)
            return super().search(query, top_k)

    source = RecordQueries()
    rag = CriticRAG(source, RetryClient(), LowNLI(), max_attempts=2,
                    reformulator=lambda query, reason: ("related policy details", {}))
    rag.run("What is Aurora?")
    assert source.queries == ["What is Aurora?", "What is Aurora?\nrelated policy details"]


def test_failed_optional_reformulation_keeps_original_question():
    class FailedRewrite(RetryClient):
        def reformulate(self, query, reason):
            raise RuntimeError("token limit")

    rag = CriticRAG(Retriever(), FailedRewrite(), LowNLI(), max_attempts=2)
    state = rag.run("What is Aurora?")
    assert state["attempt_number"] == 2
    assert state["query"] == "What is Aurora?"
    assert state["refusal"] is True


def test_ollama_does_not_return_a_truncated_answer(monkeypatch):
    import io
    import json
    import pytest
    from app.rag.clients import OllamaClient

    data = {"message": {"content": "unfinished response"}, "done_reason": "length"}
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(data).encode()))
    client = OllamaClient("http://localhost:11434", "test", "test")
    with pytest.raises(RuntimeError, match="output token budget"):
        client.generate("Question?", [{"text": "Source", "metadata": {}}])


def test_table_premises_keep_each_value_attached_to_the_correct_row():
    from app.rag.clients import evidence_text

    table = "| Plan | P1 target | Seats |\n|---|---|---|\n| Alpha | 1 hour | 3 |\n| Beta | 5 hours | 10 |"
    rendered = evidence_text(table)
    assert "For plan Alpha, p1 target is 1 hour." in rendered
    assert "For plan Beta, p1 target is 5 hours." in rendered
    assert "For plan Alpha, seats is 3." in rendered
    assert "For plan Alpha, p1 target is 1 hour. For plan Alpha, seats is 3." in rendered


def test_labelled_bullet_preserves_routing_subject():
    from app.rag.clients import evidence_text

    text = "- Priority High: major interruption. Route to the operations queue."
    assert "For Priority High, route to the operations queue." in evidence_text(text)


def test_grounding_keeps_asserted_fact_and_removes_reporting_wrapper():
    answer = 'No. Automatic replies do not meet the target. This is stated in the policy: "Automatic replies do not meet the target." [0]'
    assert NLIValidator._claims(answer) == ["Automatic replies do not meet the target."]
    assert NLIValidator._lexical_score("[0]", [{"text": "Evidence"}]) == 0.0


def test_unambiguous_approval_rule_uses_exact_clause_before_generation():
    class ApprovalSource:
        def search(self, query, top_k):
            return [{"text": "Amounts above ₹300 and up to ₹700 require supervisor approval.",
                     "metadata": {}}]

    class NoGenerator(Client):
        def generate(self, query, chunks):
            raise AssertionError("The matched approval clause is sufficient for a draft")

    state = CriticRAG(ApprovalSource(), NoGenerator(), NLI(), max_attempts=1).run("Who approves an amount of ₹500?")
    assert state["trace"][0]["extractive"]
    assert "supervisor approval" in state["generated_answer"]
    assert not state["refusal"]


def test_numeric_match_alone_does_not_bypass_generation():
    from app.rag.bounds import comparison, direct_rule

    question = "What was the price of an item that cost ₹500?"
    source = {"text": "Amounts above ₹300 and up to ₹700 require supervisor approval."}
    _, clause, checks = comparison(question, [source])
    source.update(matched_clause=clause, comparisons=checks)
    assert direct_rule(question, source) is None


def test_citation_repair_rechecks_complete_draft_against_correct_source():
    class Sources:
        def search(self, query, top_k):
            return [{"text": "Aurora is the project.", "metadata": {}},
                    {"text": "Orion is a different project.", "metadata": {}}]

    class WrongCitation(Client):
        def generate(self, query, chunks):
            return "The project is Aurora [1].", {}

        def reformulate(self, query, reason):
            return query, {}

    class SourceNLI:
        reliable = True

        def score(self, answer, chunks):
            return .99 if chunks[0]["text"].startswith("Aurora") else .05

    state = CriticRAG(Sources(), WrongCitation(), SourceNLI(), max_attempts=2).run("Which project?")
    assert state["refusal"] is False
    assert state["attempt_number"] == 2
    assert state["generated_answer"] == "The project is Aurora. [0]"
    assert state["trace"][-1]["extractive"]


def test_rejected_direct_numeric_draft_is_not_repeated_verbatim():
    class ApprovalSource:
        def search(self, query, top_k):
            return [{"text": "Amounts above ₹300 and up to ₹700 require supervisor approval.",
                     "metadata": {}}]

    class RetryApproval(RetryClient):
        def generate(self, query, chunks):
            return "The applicable approver is the supervisor for amounts above ₹300 and up to ₹700. [0]", {}

        def critique(self, query, answer, chunks):
            return {"verdict": "accept" if answer.startswith("The applicable approver") else "retry"}, {}

    state = CriticRAG(ApprovalSource(), RetryApproval(), NLI(), max_attempts=2).run("Who approves an amount of ₹500?")
    assert not state["refusal"]
    assert state["trace"][0]["extractive"] and not state["trace"][1]["extractive"]


def test_compound_question_keeps_generation_on_retry():
    class Ranked(Retriever):
        ranker = type("Ranker", (), {"predict": lambda self, pairs, **kw: [.99] * len(pairs)})()

    state = CriticRAG(Ranked(), RetryClient(), NLI(), max_attempts=2).run("What is the project, and who owns it?")
    assert not state["trace"][1]["extractive"]


def test_missing_required_value_never_implies_positive_eligibility():
    from app.rag.bounds import comparison, direct_rule

    chunk = {"text": "Monthly purchases qualify for refund within 8 days, provided fewer than 20 runs are used."}
    question = "A monthly customer used 5 runs. Do they qualify?"
    _, clause, checks = comparison(question, [chunk])
    assert direct_rule(question, {"matched_clause": clause, "comparisons": checks}) is None
    question = "A monthly customer used 20 runs. Do they qualify?"
    _, clause, checks = comparison(question, [chunk])
    assert direct_rule(question, {"matched_clause": clause, "comparisons": checks}).startswith("No.")


def test_named_period_day_deadline_does_not_match_unrelated_deadline():
    from app.rag.bounds import comparison

    chunks = [{"text": "Monthly purchases qualify for refund within 8 days. Claims must be filed within 20 days."},
              {"text": "Annual purchases qualify for refund within 15 days."}]
    result = comparison("Which rule applies to a monthly refund on day 9?", chunks)
    assert result[0] == 0 and "9 <= 8 is False" in result[2]
    assert comparison("What if the contract states 30 days?", chunks) is None


def test_rule_precedence_retry_keeps_context_and_generates_a_decision():
    class Policies:
        def search(self, query, top_k):
            return [
                {"text": "Monthly purchases qualify for refund within 8 days.", "metadata": {}, "relevance": .99},
                {"text": "Other commercial rules.", "metadata": {}, "relevance": .95},
                {"text": "Verified exceptions require finance approval.", "metadata": {}, "relevance": .90},
            ]

    class RecordingClient(RetryClient):
        def generate(self, query, chunks):
            assert len(chunks) == 3
            return "The standard rule has an 8-day deadline. [0]", {}

    state = CriticRAG(Policies(), RecordingClient(), NLI(), max_attempts=2).run(
        "Which rule applies to a monthly refund on day 9?")
    assert not state["trace"][1]["extractive"]


def test_compound_numeric_question_does_not_use_single_rule():
    class Policies:
        def search(self, query, top_k):
            return [{"text": "Amounts above ₹300 and up to ₹700 require supervisor approval.",
                     "metadata": {}, "relevance": .99},
                    {"text": "Submit approvals through the finance portal.",
                     "metadata": {}, "relevance": .95}]

    class RecordingClient(RetryClient):
        def generate(self, query, chunks):
            assert len(chunks) == 2
            return "Supervisor approval is required [0]. Submit through the finance portal [1].", {}

    state = CriticRAG(Policies(), RecordingClient(), NLI(), max_attempts=2).run(
        "Who approves an amount of ₹500, and where do I submit it?")
    assert all(not entry["extractive"] for entry in state["trace"])
