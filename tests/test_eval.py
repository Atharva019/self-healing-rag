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
