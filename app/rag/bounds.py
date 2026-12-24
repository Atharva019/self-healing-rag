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
    for unit, value, _ in _values(re.sub(r"\bday (\d+)\b", r"\1 days", question, flags=re.I)):
        if unit in values:
            return None
        values[unit] = value
    words = set(re.findall(r"\w+", question.lower()))
    standalone_day = set(values) == {"day"}
    # A bare duration is ambiguous unless the question names a billing period
    # and asks about eligibility/refunds.
    if not values or (standalone_day and (not words & {"monthly", "annual"}
            or not re.search(r"\b(?:refund\w*|qualif\w*|eligib\w*)\b", question, re.I))):
        return None
    matches = []
    for index, chunk in enumerate(chunks):
        for clause in re.split(r"(?<=[.!?;])\s+|\n", sanitize(chunk["text"])):
            if len(clause) > 600:
                continue
            periods = set(re.findall(r"\b(monthly|annual)\b", clause.lower()))
            if standalone_day and (not periods or not re.search(r"\b(?:refund\w*|qualif\w*|eligib\w*)\b", clause, re.I)):
                continue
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
    """Detect incompatible percentages, arithmetic, or eligibility decisions."""
    for left, operator, right, result in re.findall(
            r"(\d+(?:\.\d+)?)\s*(<=|>=|<|>|≤|≥)\s*(\d+(?:\.\d+)?)\s+is\s+(true|false)", answer, re.I):
        operator = operator.replace("≤", "<=").replace("≥", ">=")
        a, b = Decimal(left), Decimal(right)
        actual = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[operator]
        if actual != (result.lower() == "true"):
            return True
    if not chunks or not chunks[0].get("matched_clause"):
        return False

    def percentages(text):
        return {value for unit, value, _ in _values(text) if unit == "%"}

    rule = chunks[0]["matched_clause"]
    allowed = percentages(rule)
    if allowed and percentages(answer) - allowed - percentages(question):
        return True
    # A boundary value may appear in the rule but cannot serve as the credit.
    credit_rate = r"(\d+(?:\.\d+)?)\s*%\s+(?:service\s+)?credit\b"
    rate = re.findall(credit_rate, rule, re.I)
    claimed = re.findall(credit_rate, answer, re.I)
    if rate and claimed and set(map(Decimal, claimed)) != set(map(Decimal, rate)):
        return True
    expected = eligibility(question, chunks[0])
    decision = re.match(r"\s*(?:\[\d+\]\s*)?(yes|no)\b", answer, re.I)
    return expected is not None and decision is not None and expected != (decision.group(1).lower() == "yes")


def eligibility(question, chunk):
    """Determine whether the stated quantities satisfy an explicitly matched eligibility rule."""
    clause = chunk.get("matched_clause", "")
    checks = chunk.get("comparisons", "")
    if not (re.search(r"\b(?:qualif\w*|eligib\w*)\b", question, re.I)
            and re.search(r"\b(?:qualif\w*|eligib\w*)\b", clause, re.I)
            and "run:" in checks and "₹:" not in checks and "%:" not in checks):
        return None
    if " is False" in checks:
        return False
    required = {unit for unit, _, start in _values(clause) if BOUND.search(clause[:start])}
    observed = {unit for unit, _, _ in _values(question)}
    return True if required <= observed else None


def rule_excerpt(question, chunk):
    rule = chunk["matched_clause"].rstrip(";")
    decision = eligibility(question, chunk)
    if decision is True:
        return f"Yes, the given quantities satisfy the numerical limits, provided this rule applies. {rule} [0]"
    if decision is False:
        return f"No, the given quantities fail at least one numerical limit under this rule. {rule} [0]"
    return f"{rule} [0]"


def direct_rule(question, chunk):
    """Only use an exact clause when its decision type matches the question."""
    clause = chunk.get("matched_clause", "")
    checks = chunk.get("comparisons", "")
    if eligibility(question, chunk) is not None:
        return rule_excerpt(question, chunk)
    if ("₹:" in checks and re.search(r"\bwho\b.*\bapprov", question, re.I)
            and re.search(r"\bapprov", clause, re.I)):
        return rule_excerpt(question, chunk)
    if ("%:" in checks and re.search(r"\bcredit\b", question, re.I)
            and re.search(r"\d+(?:\.\d+)?\s*%\s+(?:service\s+)?credit\b", clause, re.I)):
        return rule_excerpt(question, chunk)
    return None
