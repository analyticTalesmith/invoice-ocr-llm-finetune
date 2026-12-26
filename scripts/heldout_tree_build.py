"""Held-out set in layout-tree text: the same 318 invoices, order, prompts and targets as
data/heldout/heldout.jsonl, with only the OCR text re-read by the layout-tree reader from the
OCR cache (scripts/ocr03_cache.py). Prints counts only.

usage: python scripts/heldout_tree_build.py   -> data/heldout/heldout_v3.jsonl
"""
import json
from pathlib import Path

from invoice_extract import serialize_pages
from ocr03_cache import load
from pilot_build import read, write

H = Path("data/heldout")


def main():
    rows, columns = read(H / "heldout.jsonl"), {r["id"]: r for r in read(H / "heldout_v2.jsonl")}
    changed_rows = changed_columns = 0
    for row in rows:
        pages, separators = load(row["id"])
        text = serialize_pages(pages, layout="tree", separators=separators)
        changed_rows += text != row["messages"][1]["content"]
        changed_columns += text != columns[row["id"]]["messages"][1]["content"]
        row["messages"][1]["content"] = text
    write(H / "heldout_v3.jsonl", rows)
    print(json.dumps({"n": len(rows), "differs_from_rows": changed_rows, "differs_from_columns": changed_columns}))


if __name__ == "__main__":
    main()
