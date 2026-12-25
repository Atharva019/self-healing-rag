"""Compare full-mode answers on matching questions from two saved runs."""
import argparse
import csv
from statistics import mean


def full_answers(path):
    answers = {}
    with open(path, encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != "full":
                continue
            case = int(row["id"])
            if case in answers:
                raise ValueError(f"Duplicate full-mode question {case} in {path}")
            answers[case] = row
    if not answers:
        raise ValueError(f"No full-mode answers in {path}")
    return answers


def question_list(ids):
    return ", ".join(f"Q{i}" for i in sorted(ids)) or "none"


def compare(before, after):
    runs = [full_answers(path) for path in (before, after)]
    models = {row["model"] for run in runs for row in run.values()}
    if len(models) != 1:
        raise ValueError("Use the same model in both runs")

    shared = runs[0].keys() & runs[1].keys()
    print(f"## Full-mode comparison for {models.pop()}\n")
    for name, run, path in zip(("Baseline", "Current"), runs, (before, after)):
        errors = {i for i, row in run.items() if row.get("error") == "1"}
        shared -= errors
        print(f"- {name} (`{path}`) recorded {len(run)} questions. Failed requests — {question_list(errors)}.")
    if not shared:
        raise ValueError("No matching questions completed in both runs")

    print(f"\n{len(shared)} questions completed in both runs. Each row uses paired observations.\n")
    print("| Metric | Pairs | Baseline | Current | Change |")
    print("|---|---:|---:|---:|---:|")
    for metric in ("correct", "refused", "citation", "faithfulness", "seconds", "first_token", "calls"):
        ids = [i for i in shared if all(run[i][metric] != "" for run in runs)]
        if not ids:
            continue
        old, new = [mean(float(run[i][metric]) for i in ids) for run in runs]
        if metric in ("seconds", "first_token", "calls"):
            cells = f"{old:.2f} | {new:.2f} | {new - old:+.2f}"
        else:
            cells = f"{old:.1%} | {new:.1%} | {(new - old) * 100:+.1f} pp"
        print(f"| {metric} | {len(ids)} | {cells} |")

    old_correct, new_correct = [{i for i in shared if run[i]["correct"] == "1"} for run in runs]
    print(f"\n- Newly correct questions — {question_list(new_correct - old_correct)}")
    print(f"- Regressions — {question_list(old_correct - new_correct)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("current")
    args = parser.parse_args()
    compare(args.baseline, args.current)
