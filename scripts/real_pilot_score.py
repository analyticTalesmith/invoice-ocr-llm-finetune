"""Score the real-invoice pilot: rules, untuned, run 5 and Claude on the same redacted text.

Reads data/real_pilot/gold.jsonl and preds_ARM.jsonl; scores the arms whose predictions are complete.
Prints counts only; writes per-invoice outcomes to data/real_pilot/outcomes.json (local only).
"""
import json
from pathlib import Path

from heldout_score import SKILL_FIELDS, four, read, sign_test
from invoice_extract import parse_prediction, score_document
from rules_baseline import extract

ROOT = Path("data/real_pilot")
GROUPS = {"all": "", "district": "cdd-", "tv": "fcc-"}


def main():
    gold = {r["id"]: r["gold"] for r in read(ROOT / "gold.jsonl")}
    answers = {"rules": {r["id"]: extract(r["messages"][1]["content"]) for r in read(ROOT / "pilot.jsonl")}}
    for arm in ("untuned", "run5", "claude"):
        path = ROOT / f"preds_{arm}.jsonl"
        rows = read(path) if path.exists() else []
        if {r["id"] for r in rows} == set(gold):
            answers[arm] = {r["id"]: parse_prediction(r["output"]) for r in rows}
        else:
            print(f"{arm}: {len(rows)} of {len(gold)} predictions, not scored")
    scores = {arm: {i: score_document(a[i], gold[i]) for i in gold} for arm, a in answers.items()}
    for group, prefix in GROUPS.items():
        ids = [i for i in gold if i.startswith(prefix)]
        for arm, s in scores.items():
            fields = {f: sum(s[i]["fields"][f] for i in ids) for f in SKILL_FIELDS + ["currency"]}
            print(group, arm, f"{sum(four(s[i]) for i in ids)}/{len(ids)} all four", json.dumps(fields))
    names = list(scores)
    for a in names:
        for b in names[names.index(a) + 1:]:
            wins = [sum(four(scores[x][i]) and not four(scores[y][i]) for i in gold) for x, y in ((a, b), (b, a))]
            print(f"{a} only {wins[0]}, {b} only {wins[1]}, p={sign_test(*wins)}")
    (ROOT / "outcomes.json").write_text(json.dumps(
        {i: {arm: {"answer": answers[arm][i], "outcomes": scores[arm][i]["outcomes"]} for arm in names} for i in gold},
        indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
