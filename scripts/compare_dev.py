"""Compare dev predictions across models, overall and split by seen/unseen layout. Prints rates only.

usage: python scripts/compare_dev.py NAME [NAME ...]   (reads data/docile/derived/preds_dev_NAME.jsonl)
"""
import json
import sys

from counts_only import run_counts_only
from invoice_extract import FIELDS, parse_prediction, score_document

D = "data/docile/derived"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    gold = {g["id"]: g["gold"] for g in read(f"{D}/dev_gold.jsonl")}
    unseen = set(json.load(open(f"{D}/dev_split.json"))["unseen"])
    parts = {"all": list(gold), "unseen": [i for i in gold if i in unseen],
             "seen": [i for i in gold if i not in unseen]}
    for name in sys.argv[1:]:
        preds = {p["id"]: p["output"] for p in read(f"{D}/preds_dev_{name}.jsonl")}
        scores = {i: score_document(parse_prediction(preds.get(i, "")), gold[i]) for i in gold}
        row = {"model": name}
        for part, ids in parts.items():
            row[f"exact_{part}"] = round(sum(scores[i]["exact"] for i in ids) / len(ids), 3)
        for field in FIELDS:
            row[f"{field}_unseen"] = round(sum(scores[i]["fields"][field] for i in parts["unseen"]) / len(parts["unseen"]), 3)
        print(json.dumps(row))


if __name__ == "__main__":
    run_counts_only(main)
