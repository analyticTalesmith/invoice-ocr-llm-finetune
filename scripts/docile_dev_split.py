"""Carve a dev set out of DocILE train, by layout cluster. Prints counts only.

Dev has two parts, mirroring DocILE val's mix of seen and unseen layouts:
  unseen: every document of randomly chosen clusters, removed from training entirely
  seen:   single documents from clusters that keep at least one document in training

Reads data/docile/derived/train.jsonl and train_gold.jsonl (from docile_build.py) and writes,
in the same folder: train_fit.jsonl, dev.jsonl, dev_gold.jsonl and dev_split.json (ids per part).
The seed fixes the split, so every run trains and is judged on the same documents.

Usage: python scripts/docile_dev_split.py [UNSEEN_DOCS] [SEEN_DOCS] [SEED]
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from docile.dataset import Dataset

from counts_only import run_counts_only

DATA_DIR = Path("data/docile")
DERIVED = DATA_DIR / "derived"
UNSEEN_DOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEEN_DOCS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
# Unseen layouts come from clusters of at most this size, so the unseen part spans many layouts
# instead of a few large ones (one large cluster would dominate the score).
MAX_UNSEEN_CLUSTER = 10


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def choose_dev(cluster_of, rng):
    """Return (unseen_ids, seen_ids) drawn from the documents in cluster_of."""
    members = defaultdict(list)
    for docid in sorted(cluster_of):
        members[cluster_of[docid]].append(docid)
    clusters = sorted(members)
    rng.shuffle(clusters)

    unseen, held = [], set()
    for cluster in clusters:
        if len(unseen) >= UNSEEN_DOCS:
            break
        if len(members[cluster]) > MAX_UNSEEN_CLUSTER or len(unseen) + len(members[cluster]) > UNSEEN_DOCS:
            continue
        unseen.extend(members[cluster])
        held.add(cluster)

    candidates = [c for c in clusters if c not in held and len(members[c]) >= 2]
    seen = []
    for cluster in candidates:  # one document per cluster spreads the seen part over many layouts
        if len(seen) >= SEEN_DOCS:
            break
        seen.append(rng.choice(members[cluster]))
    return unseen, seen


def main():
    examples = read_jsonl(DERIVED / "train.jsonl")
    golds = {g["id"]: g for g in read_jsonl(DERIVED / "train_gold.jsonl")}
    cluster_of = {doc.docid: doc.annotation.cluster_id
                  for doc in Dataset("train", DATA_DIR, load_ocr=False)}
    kept = {e["id"]: cluster_of[e["id"]] for e in examples}

    unseen, seen = choose_dev(kept, random.Random(SEED))
    dev_ids = set(unseen) | set(seen)
    dev_clusters = {kept[d] for d in unseen}

    train_fit = [e for e in examples if e["id"] not in dev_ids]
    dev = [e for e in examples if e["id"] in dev_ids]
    write_jsonl(DERIVED / "train_fit.jsonl", train_fit)
    write_jsonl(DERIVED / "dev.jsonl", dev)
    write_jsonl(DERIVED / "dev_gold.jsonl", [golds[e["id"]] for e in dev])
    (DERIVED / "dev_split.json").write_text(json.dumps(
        {"seed": SEED, "unseen": sorted(unseen), "seen": sorted(seen)}, indent=1), encoding="utf-8")

    fit_clusters = {kept[e["id"]] for e in train_fit}
    print(json.dumps({
        "train_examples_in": len(examples),
        "train_fit": len(train_fit), "train_fit_clusters": len(fit_clusters),
        "dev": len(dev), "dev_unseen_docs": len(unseen), "dev_unseen_clusters": len(dev_clusters),
        "dev_seen_docs": len(seen),
        "check_unseen_clusters_absent_from_train_fit": not (dev_clusters & fit_clusters),
        "check_seen_clusters_present_in_train_fit": all(kept[d] in fit_clusters for d in seen),
    }, indent=1))


if __name__ == "__main__":
    run_counts_only(main)
