"""Score part 2's final test: five models, one run each, on the same redacted text of new real invoices.

usage: python scripts/final_test_score.py [FOLDER] [ARM ...]   (default data/final_test and every arm)
Uses the frozen scorer (real_pilot_both.py) and review check, and prints counts only. The main question is
untuned against A; the answers were locked in gold_both.jsonl before any model ran.
"""
import sys
from collections import Counter
from pathlib import Path

from heldout_score import read, sign_test
from invoice_extract import _outcome, parse_prediction
from real_pilot_both import FIELDS
from review_check import fields_to_review

ARMS = ["untuned", "a1", "b1", "run5", "claude"]
PAIRS = [("a1", "untuned"), ("claude", "a1"), ("b1", "untuned"), ("claude", "b1"), ("a1", "b1"), ("a1", "run5")]


def judge(answer, gold, text):
    """The wrong fields of one invoice, and the fields the review check would send to a person."""
    wrong = {f for f in FIELDS if _outcome(f, (answer or {}).get(f), gold[f]) != "correct"}
    return wrong, set(fields_to_review(answer, text))


def main(root, arms):
    gold = {r["id"]: r["gold"] for r in read(root / "gold_both.jsonl")}
    text = {r["id"]: r["messages"][1]["content"] for r in read(root / "pilot_both.jsonl")}
    right = {}
    for arm in arms:
        answers = {r["id"]: parse_prediction(r["output"]) for r in read(root / f"preds_both_{arm}.jsonl")}
        if set(answers) != set(gold):
            sys.exit(f"{arm}: {len(answers)} answers for {len(gold)} invoices")
        judged = {i: judge(answers[i], gold[i], text[i]) for i in gold}
        right[arm] = {i: not wrong for i, (wrong, _) in judged.items()}
        misses = Counter(f for wrong, _ in judged.values() for f in wrong)
        sent = [i for i, (_, flags) in judged.items() if flags]
        print(arm, f"{sum(right[arm].values())}/{len(gold)} all five |", {f: len(gold) - misses[f] for f in FIELDS})
        print(f"   review: {len(sent)} sent to a person, {sum(not right[arm][i] for i in sent)} of "
              f"{len(gold) - sum(right[arm].values())} wrong invoices caught")
    for a, b in PAIRS:
        if a in right and b in right:
            wins = [sum(right[x][i] and not right[y][i] for i in gold) for x, y in ((a, b), (b, a))]
            print(f"{a} only {wins[0]}, {b} only {wins[1]}, p={sign_test(*wins)}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/final_test"), sys.argv[2:] or ARMS)
