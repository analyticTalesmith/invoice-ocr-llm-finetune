"""Run 5 training data: 03's dev-split invoices in layout-tree text, with some names wrapped.

Same invoices, split and labels as run 3 (scripts/o3dev_build.py), but the OCR text comes from the
OCR cache (scripts/ocr03_cache.py) read by the layout-tree reader. In training examples only, the
vendor name and the customer name are each wrapped onto two lines in WRAP_SHARE of the invoices
where the name sits on a line of its own, so the model sees names that wrap as some layouts do.
Customer names are wrapped too, so a wrapped name is not itself a sign of the vendor.
The epoch-choice set (dev.jsonl) is left as read. Prints counts only.

usage: python scripts/o3dev_tree_build.py   -> data/o3dev_tree/
"""
import json
import random
from collections import Counter
from pathlib import Path

from invoice_extract import FIELDS, SYSTEM_PROMPT, serialize_pages
from o3dev_build import HELD_ASIDE
from ocr03_cache import load
from pilot_build import V1, shared_gold, write

OUT = Path("data/o3dev_tree")
WRAP_SHARE = 0.4
SEED = 5


def wrap_name(text, name, rng):
    """Split the first line that is exactly `name` onto two lines at a random word boundary.

    Returns the text unchanged when the name has one word or is not on a line of its own.
    """
    words = name.split()
    lines = text.split("\n")
    if len(words) < 2:
        return text
    for i, line in enumerate(lines):
        if line.strip() == name:
            cut = rng.randint(1, len(words) - 1)
            lines[i:i + 1] = [" ".join(words[:cut]), " ".join(words[cut:])]
            return "\n".join(lines)
    return text


def main():
    rng = random.Random(SEED)
    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    dev = [t for t in truths if t["split"] == "dev"]
    train, held, held_gold = [], [], []
    counts = Counter()
    for truth in dev:
        pages, separators = load(truth["id"])
        text = serialize_pages(pages, layout="tree", separators=separators)
        gold = shared_gold(truth, (V1 / f"{truth['id']}.html").read_text(encoding="utf-8"))
        if truth["template_id"] not in HELD_ASIDE:
            for field, name in (("vendor", truth["printed_fields"].get("vendor_name")),
                                ("customer", truth["bill_to"]["name"])):
                if not name:
                    continue
                wrapped = wrap_name(text, name, rng)
                counts[f"{field}_eligible"] += wrapped != text
                if wrapped != text and rng.random() < WRAP_SHARE:
                    text = wrapped
                    counts[f"{field}_wrapped"] += 1
        example = {"id": truth["id"], "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps({f: (gold[f][0] if gold[f] else None) for f in FIELDS})},
        ]}
        if truth["template_id"] in HELD_ASIDE:
            held.append(example)
            held_gold.append({"id": truth["id"], "gold": gold, "clarity": truth["clarity"],
                              "scan": truth["scan"], "template_id": truth["template_id"]})
        else:
            train.append(example)
    write(OUT / "train_fit.jsonl", train)
    write(OUT / "dev.jsonl", held)
    write(OUT / "dev_gold.jsonl", held_gold)
    print(json.dumps({"train": len(train), "dev": len(held), **counts}))


if __name__ == "__main__":
    main()
