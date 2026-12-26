"""The layout-check on DocILE's real invoices (validation split): how often the gold vendor name
comes out on a line of its own under each reader. Model-free. Prints rates only: no document
content leaves this script (DocILE may not be distributed).

usage: python scripts/docile_layout_check.py [LIMIT]
"""
import json
import sys
from pathlib import Path

import numpy as np
from docile.dataset import CachingConfig, Dataset

from docile_build import document_words
from invoice_extract import find_separators, serialize_pages
from layout_check import LAYOUTS, alone

DATA_DIR = Path("data/docile")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    gold = {}
    with open(DATA_DIR / "derived" / "val_gold.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            gold[row["id"]] = row["gold"]["vendor"]
    hits, n = dict.fromkeys(LAYOUTS, 0), 0
    for document in Dataset("val", DATA_DIR, cache_images=CachingConfig.OFF):
        names = gold.get(document.docid)
        if not names:
            continue
        pages = document_words(document)
        separators = [find_separators(np.asarray(document.page_image(p).convert("RGB")))
                      for p in range(document.page_count)]
        n += 1
        for layout in LAYOUTS:
            text = serialize_pages(pages, layout=layout, separators=separators if layout == "tree" else None)
            hits[layout] += any(alone(name, text) for name in names)
        if limit and n >= limit:
            break
    print(json.dumps({"docile_val_with_vendor": n, **{k: round(v / n, 3) for k, v in hits.items()}}))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # type only: a message could quote document content
        print(f"failed with {type(error).__name__}")
        raise SystemExit(1)
