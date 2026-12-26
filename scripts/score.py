"""Score predictions against gold. Prints aggregates only.

Usage: uv run python scripts/score.py GOLD.jsonl PREDICTIONS.jsonl
  GOLD.jsonl         {"id", "gold": {field: [accepted printed values]}}
  PREDICTIONS.jsonl  {"id", "output": raw model text}
A gold document with no prediction counts as an invalid (all-wrong) answer.
"""

import json
import sys
from collections import Counter

from invoice_extract import FIELDS, parse_prediction, score_document


def load(path, key):
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row[key] for row in map(json.loads, f)}


def score(gold_path, pred_path):
    gold = load(gold_path, "gold")
    preds = load(pred_path, "output")
    results = [score_document(parse_prediction(preds[i]) if i in preds else None, g)
               for i, g in gold.items()]
    n = len(results)
    summary = {
        "documents": n,
        "missing_predictions": sum(i not in preds for i in gold),
        "valid_json": sum(r["valid_json"] for r in results) / n,
        "exact_match": sum(r["exact"] for r in results) / n,
        "fields": {f: sum(r["fields"][f] for r in results) / n for f in FIELDS},
        "outcomes": {f: dict(Counter(r["outcomes"][f] for r in results)) for f in FIELDS},
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=2))
