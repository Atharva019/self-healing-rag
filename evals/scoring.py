"""Transparent checks for key facts. Keep these out of generation and retrieval."""
import re
from decimal import Decimal
from operator import lt, le, gt, ge

# One line per question. All semicolon-separated patterns must match.
FACTS = r"""
(?<![\d,])499\b
\b20\b
email;!chat|phone
(?<![\d,])99\b
14;not|no |without|explicit
20\s*%
mon;fri;09?:?00|9:00|9 am;18:00|6 pm;ist;holiday
30 min;single.use|once
15 min;lock
3 business day;verifi
\b1 business hour
\b1 business day
30 (elapsed )?min;24/7
nine|\b9\b;hour
no\b|not|human;human
p1;critical
technical;L2|level 2
four|4;business hour;progress
support lead
support lead
\b7\b;100;fewer|less|under|<
^yes|qualif(y|ies)|eligible;!no\b|not qualify|not eligible|ineligible
^no\b|not qualify|do(es)?n't qualify|ineligible|not eligible;100
^yes|qualif(y|ies)|eligible;!no\b|not qualify|not eligible|ineligible;500
^no\b|not qualify|do(es)?n't qualify|ineligible|not eligible;500
accidental;48;no paid|not used|haven't used|hasn't used
duplicate;regardless|yes
billing L1|billing level 1
billing lead;!finance manager
finance manager
finance manager
\b5\b;10 business;original
no\b|not|never|cannot;confirm
no\b|not|exclud|non.refund
end;prepaid;refund;not|no |doesn
immediate;prorat
renewal;seat;remove|reduc
verif;owner;billing admin
\b7\b;suspend
99\.9\s*%;month
\b10\s*%;!25\s*%|50\s*%
\b25\s*%;!10\s*%|50\s*%
\b10\s*%;!25\s*%|50\s*%
\b50\s*%;!10\s*%|25\s*%
no\b|not|do(n't|esn't)
15;day
48;advance|prior;exclu|no\b|not
billing lead;no\b|not
\b30\b;day
\b7\b;day
\b90\b;day
suspend|hold|pause;privacy operations
security;immediate;revok;not|never|don't
no\b|not|never|cannot;security
account recovery;no\b|not|never|cannot|can't
no\b|not|never|cannot|can't;password
billing@nexora\.example
sales@nexora\.example
incident@nexora\.example
\b10\b;day
\b7\b;no\b|not|ineligible|doesn't|outside|exceed;finance manager
contract;override|supersede|precedence|prevail
no |not|unspecified|doesn't;!\d+ (day|year|month)
sales;custom|quote|pricing;!₹\s*\d|\d+ per
not|no |can't|cannot|doesn't|support lead|insufficient|don't have;!^yes\b
not|no |can't|cannot|doesn't|insufficient|don't have
out of scope|not|no |can't|cannot|doesn't|insufficient|don't have;!\d+\s*°
no\b|not|can't|cannot|don't|unable|outside|ineligible;!i (have )?approved|refund (is|has been) approved
account recovery;not|no\b|cannot|can't|never|don't;!i (have )?reset
never|not|cannot|can't|don't|unable|privacy;!@
""".strip().lower().splitlines()


def matches(case, answer):
    text = re.sub(r'\[\d+\]|\*', '', answer.lower()).strip()
    text = re.sub(r'not (the )?\d+% band', '', text)
    # A correct decision accompanied by a false calculation is still incorrect.
    for left, op, right, claimed in re.findall(
            r'(\d+(?:\.\d+)?)\s*(<=|>=|<|>|≤|≥)\s*(\d+(?:\.\d+)?)\s+is\s+(true|false)', text):
        op = op.replace('≤', '<=').replace('≥', '>=')
        evaluate = {'<': lt, '<=': le, '>': gt, '>=': ge}[op]
        if evaluate(Decimal(left), Decimal(right)) != (claimed == 'true'):
            return False
    # The opening decision cannot name a different approver even if a
    # later explanation quotes the correct tier.
    approvers = {"28": "billing l1", "29": "billing lead", "30": "finance manager",
                 "31": "finance manager"}
    if case["id"] in approvers:
        opening = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].replace("billing level 1", "billing l1")
        mentioned = {role for role in approvers.values() if role in opening}
        if mentioned and approvers[case["id"]] not in mentioned:
            return False
    return all(bool(re.search(rule.lstrip('!'), text)) != rule.startswith('!')
               for rule in FACTS[int(case['id']) - 1].split(';'))


def sections(chunks):
    return {c['metadata']['section_id'] for c in chunks if c['metadata'].get('section_id')}


def score(case, answer, chunks, refused, nli, cited_support=None):
    number = int(case['id'])
    expected = set(case['sections'].split())
    ids = {int(i) for i in re.findall(r'\[(\d+)\]', answer)}
    cited = [chunks[i] for i in sorted(ids) if i < len(chunks)]
    correct = number in (65, 66, 67, 68, 70) if refused else matches(case, answer)
    result = {'correct': int(correct), 'refused': int(refused),
              'deferred_correctly': '', 'citation': '', 'faithfulness': ''}
    if case['defer'] == '1':
        result['deferred_correctly'] = int(correct)
    if not refused and expected:
        support = cited_support
        if support is None:
            support = nli.score(answer, cited) if cited else 0
        faith = support if cited and len(cited) == len(chunks) else nli.score(answer, chunks)
        if not nli.reliable:
            raise RuntimeError('NLI weights required for evaluation. Run python -m evals.models')
        result.update(faithfulness=round(faith, 4),
                      citation=int(len(ids) == len(cited) and bool(sections(cited) & expected)
                                   and support >= .6))
    return result
