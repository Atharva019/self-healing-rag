import csv
from pathlib import Path

from evals.scoring import FACTS, matches, score


def test_golden_set_and_boundaries():
    rows = list(csv.DictReader(Path("evals/questions.csv").read_text().splitlines()))
    assert len(FACTS) == len(rows) == 70
    assert [int(c['id']) for c in rows] == list(range(1, 71))
    assert all(matches(c, c["expected"]) for c in rows)
    assert not matches(rows[42], "25% [0]")
    assert not matches(rows[22], "Yes, 100 qualifies.")
    assert not matches(rows[63], "Sales sets custom pricing at ₹500.")
    assert score(rows[65], "", [], True, None)["correct"]
    assert not score(rows[63], "", [], True, None)["correct"]


def test_wrong_source_fails_even_if_answer_matches():
    class Entails:
        reliable = True

        def score(self, answer, chunks):
            return 1.0

    case = {'id': '1', 'sections': 'PLAN-01', 'defer': '0'}
    chunks = [{'metadata': {'section_id': 'BILL-01'}}]
    assert not score(case, '₹499 [0]', chunks, False, Entails())['citation']


def test_continuation_windows_keep_labels_without_changing_embedded_text():
    from evals.run import windows

    chunks = list(windows("## Title (DOC-01)\nA B C D E F", 3, 0))
    assert chunks[-1].section_id == "DOC-01"
    assert chunks[-1].text == "D E F"


def test_does_not_confuse_thousand_separator_or_unrelated_amounts():
    assert not matches({'id': '1'}, '₹1,499 per month')
    assert not matches({'id': '4'}, '₹199 per seat')


def test_modes_share_draft_but_distinguish_llm_and_nli(monkeypatch):
    from evals import run

    class Search:
        def search(self, query, top_k):
            return [{"text": "Price ₹499.", "metadata": {"section_id": "PLAN-01"}}]

    class Model:
        def generate(self, query, chunks):
            return "₹499 [0]", {}

        def critique(self, query, answer, chunks):
            return {"verdict": "accept"}, {}

        def reformulate(self, query, reason):
            return query, {}

    class Reject:
        reliable = True

        def score(self, answer, chunks):
            return .1

    monkeypatch.setattr(run, "OllamaClient", lambda *args: Model())
    case = {"id": "1", "question": "Price?", "sections": "PLAN-01", "defer": "0"}
    rows = list(run.answers([case], Search(), "unused", Reject()))
    assert [r["calls"] for r in rows] == [1, 2, 2, 8]
    assert [r["refused"] for r in rows] == [0, 0, 0, 1]


def test_correct_decision_with_false_calculation_fails():
    assert not matches({'id': '24'}, "10 <= 14 is False. Yes, the customer qualifies.")


def test_failed_model_case_is_recorded_without_aborting_benchmark(monkeypatch):
    from evals import run

    class Search:
        def search(self, query, top_k):
            return [{"text": "Price ₹499.", "metadata": {"section_id": "PLAN-01"}}]

    class Unavailable:
        def generate(self, query, chunks):
            raise RuntimeError("model temporarily unavailable")

    monkeypatch.setattr(run, "OllamaClient", lambda *args: Unavailable())
    case = {"id": "1", "question": "Price?", "sections": "PLAN-01", "defer": "0"}
    rows = list(run.answers([case, case], Search(), "unused", None))
    assert len(rows) == 8 and all(row["error"] == 1 and row["correct"] == 0 for row in rows)


def test_retrieval_hit_requires_matching_document():
    from evals.run import found

    assert found([{"metadata": {"document_id": "aster", "section_id": "PLAN-01"}}]) == set()
    assert found([{"metadata": {"document_id": "policy", "section_id": "PLAN-01"}}]) == {"PLAN-01"}


def test_wrong_opening_approval_decision_does_not_pass():
    assert not matches({"id": "28"}, "₹1,499 needs Billing Lead approval. Up to ₹2,000 requires Billing L1.")
    assert matches({"id": "28"}, "Billing L1, because ₹1,499 is within the ₹2,000 limit.")


def test_compare_pairs_completed_questions_and_scored_citations(tmp_path, capsys):
    from evals.compare import compare

    header = "mode,id,model,correct,refused,citation,faithfulness,seconds,first_token,calls,error\n"
    before, after = tmp_path / "before.csv", tmp_path / "after.csv"
    before.write_text(header + "full,1,m,0,1,,,4,1,3,0\nfull,2,m,1,0,1,1,2,1,2,0\n"
                      "full,3,m,0,,,,,,,1\n")
    after.write_text(header + "full,2,m,0,0,0,0,2,1,2,0\nfull,1,m,1,0,1,1,2,1,2,0\n"
                     "full,3,m,1,0,1,1,2,1,2,0\nfull,4,m,1,0,1,1,2,1,2,0\n")
    compare(before, after)
    report = capsys.readouterr().out
    assert "| correct | 2 | 50.0% | 50.0%" in report
    assert "| citation | 1 | 100.0% | 0.0%" in report
    assert "Newly correct questions — Q1\n" in report
    assert "Regressions — Q2\n" in report
    assert "Failed requests — Q3" in report
