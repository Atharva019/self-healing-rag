"""Read explicit inequalities from retrieved prose. Ambiguous matches stay with the model."""
import re
from decimal import Decimal

from .clients import sanitize


NUMBER = r"(?:\d{1,3}(?:,\d{3}){1,5}|\d{1,18})(?:\.\d{1,8})?"
VALUE = re.compile(rf"(?<![\d.,-])(?:₹\s*{NUMBER}(?!\d|[.,]\d)|{NUMBER}\s*%|"
                   rf"{NUMBER}\s+(?:(?:calendar|automation) )?(?:days?|runs?)\b)", re.I)
BOUND = re.compile(r"(up to but not including|up to and including|up to|within|from|above|below|fewer than)\s*$", re.I)
OPS = {"up to but not including": "<", "up to and including": "<=", "up to": "<=",
       "within": "<=", "from": ">=", "above": ">", "below": "<", "fewer than": "<"}


def _values(text):
    for m in VALUE.finditer(text):
        unit = re.search(r"₹|%|day|run", m.group(), re.I).group().lower()
        yield unit, Decimal(re.search(NUMBER, m.group()).group().replace(",", "")), m.start()


def comparison(question, chunks):
    values = {}
    for unit, value, _ in _values(question):
        if unit in values:
            return None
        values[unit] = value
    # Standalone durations can refer to unrelated deadlines or an overriding contract.
    if not values or set(values) == {"day"}:
        return None
    words = set(re.findall(r"\w+", question.lower()))
    matches = []
    for index, chunk in enumerate(chunks):
        for clause in re.split(r"(?<=[.!?;])\s+|\n", sanitize(chunk["text"])):
            if len(clause) > 600:
                continue
            periods = set(re.findall(r"\b(monthly|annual)\b", clause.lower()))
            if periods and values.keys() & {"run", "day"} and not periods.intersection(words):
                continue
            checks = []
            for unit, limit, start in _values(clause):
                bound = BOUND.search(clause[:start])
                if unit not in values or not bound:
                    continue
                op = OPS[bound.group(1).lower()]
                value = values[unit]
                fits = {"<": value < limit, "<=": value <= limit, ">": value > limit, ">=": value >= limit}[op]
                checks.append((unit, fits, f"{unit}: {value} {op} {limit} is {fits}"))
            if not checks or set(values) != {c[0] for c in checks}:
                continue
            if any(not ok for unit, ok, _ in checks if unit in ("₹", "%")):
                continue
            matches.append((index, clause, ", ".join(c[2] for c in checks)))
    if len(matches) == 1:
        return matches[0]
    return None


def conflicts(question, answer, chunks):
    """A percentage from a neighboring tier can look entailed by the same paragraph."""
    if not chunks or not chunks[0].get("matched_clause"):
        return False

    def percentages(text):
        return {value for unit, value, _ in _values(text) if unit == "%"}

    allowed = percentages(chunks[0]["matched_clause"])
    return bool(allowed and percentages(answer) - allowed - percentages(question))
