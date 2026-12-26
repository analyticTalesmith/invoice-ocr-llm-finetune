"""Compare the three readers on 03's dev invoices, without any model: how often a name comes out
on a line of its own (or across two consecutive lines of their own, for a name that wraps),
rather than sharing its line with words from a neighbouring block.

  vendor    the gold vendor name
  customer  "Larkspur & Pine Studio", the bill-to name on every 03 invoice

A name split by words from a neighbouring block is the failure the layout-tree reader targets.
Uses the OCR cache (scripts/ocr03_cache.py). Dev split only: the held-out set is not looked at.
Prints rates only.

usage: python scripts/layout_check.py
"""
import json
from collections import defaultdict
from pathlib import Path

from invoice_extract import normalize_text, serialize_pages
from ocr03_cache import OUT, load
from pilot_build import V1, shared_gold

CUSTOMER = "Larkspur & Pine Studio"
LAYOUTS = ("rows", "columns", "tree")


def alone(name, text):
    """True when the name is a line by itself, or two consecutive lines together."""
    target = normalize_text(name)
    lines = [normalize_text(line) or "" for line in text.splitlines()]
    pairs = [f"{a} {b}" for a, b in zip(lines, lines[1:])]
    return target in lines + pairs


def main():
    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    dev = [t for t in truths if t["split"] == "dev" and (OUT / f"{t['id']}.json").exists()]
    hits = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    for truth in dev:
        gold = shared_gold(truth, (V1 / f"{truth['id']}.html").read_text(encoding="utf-8"))
        pages, separators = load(truth["id"])
        for group in ("all", truth["clarity"]):
            totals[group] += 1
        for layout in LAYOUTS:
            text = serialize_pages(pages, layout=layout, separators=separators if layout == "tree" else None)
            for field, name in (("vendor", gold["vendor"][0] if gold["vendor"] else None), ("customer", CUSTOMER)):
                if name and alone(name, text):
                    for group in ("all", truth["clarity"]):
                        hits[(group, field)][layout] += 1
    for group in ("all", "clean", "typical", "muddled"):
        for field in ("vendor", "customer"):
            print(json.dumps({"group": group, "n": totals[group], "field": field,
                              **{layout: round(hits[(group, field)][layout] / totals[group], 3)
                                 for layout in LAYOUTS}}))


if __name__ == "__main__":
    main()
