"""Three checks on dev documents where the model named a vendor that is printed in the document
but no vendor is annotated: is the label missing, or is the name really not the vendor?

  1. layout:   do other training documents of the same layout cluster annotate this same name
               as the vendor (label probably missing), a different vendor, or never a vendor?
  2. fields:   does the document annotate other vendor fields (address, tax ID, ...) but no name?
  3. position: does the name sit just above or inside the annotated vendor address, or the
               customer's address?

DocILE must never be distributed: this prints and logs counts only, never names or text.

usage: python scripts/vendor_checks.py [NAME]   (reads data/docile/derived/preds_dev_NAME.jsonl,
                                                 default epoch2: run 1's kept epoch)
"""

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from counts_only import run_counts_only

D = Path("data/docile/derived")
NEAR = 0.04          # largest gap, as a fraction of page height, between a name and the block below it
INSIDE_MARGIN = 0.005


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float


def _tokens(text):
    return [t for t in (re.sub(r"[^\w]", "", w.lower()) for w in (text or "").split()) if t]


def locate_name(name, words):
    """Box around the first run of consecutive OCR words that spells the name, or None.
    words: (text, Box) pairs in reading order."""
    target = _tokens(name)
    flat = [(t, box) for text, box in words for t in _tokens(text)]
    n = len(target)
    for i in range(len(flat) - n + 1) if n else []:
        if [t for t, _ in flat[i:i + n]] == target:
            boxes = [b for _, b in flat[i:i + n]]
            return Box(min(b.left for b in boxes), min(b.top for b in boxes),
                       max(b.right for b in boxes), max(b.bottom for b in boxes))
    return None


def _next_to(name, block):
    centre_x, centre_y = (name.left + name.right) / 2, (name.top + name.bottom) / 2
    inside = (block.left - INSIDE_MARGIN <= centre_x <= block.right + INSIDE_MARGIN
              and block.top - INSIDE_MARGIN <= centre_y <= block.bottom + INSIDE_MARGIN)
    overlaps = min(name.right, block.right) > max(name.left, block.left)
    just_above = overlaps and -INSIDE_MARGIN <= block.top - name.bottom <= NEAR
    return inside or just_above


def position_verdict(name, vendor_addresses, customer_addresses):
    if not vendor_addresses and not customer_addresses:
        return "no_address_annotated"
    if any(_next_to(name, b) for b in vendor_addresses):
        return "next_to_vendor_address"
    if any(_next_to(name, b) for b in customer_addresses):
        return "next_to_customer_address"
    return "away_from_addresses"


def layout_verdict(name_core, others):
    """others: for each other document of the layout, the cores of its annotated vendor names."""
    if not others:
        return "only_document_in_layout"
    if any(name_core in names for names in others):
        return "same_name_labelled_elsewhere"
    if not any(others):
        return "layout_never_labels_vendor"
    return "layout_labels_other_vendor"


def main():
    from docile.dataset import CachingConfig, Dataset

    from invoice_extract import parse_prediction
    from vendor_errors import classify_unlabelled, core, read

    name = sys.argv[1] if len(sys.argv) > 1 else "epoch2"
    gold = {g["id"]: g["gold"] for g in read(D / "dev_gold.jsonl")}
    unseen = set(json.load(open(D / "dev_split.json"))["unseen"])
    preds = {p["id"]: p["output"] for p in read(D / f"preds_dev_{name}.jsonl")}
    ocr = {e["id"]: re.sub(r"\s+", " ", e["messages"][1]["content"].lower())
           for e in read(D / "dev.jsonl")}

    # Every annotated training-split document: its layout cluster and the cores of its vendor names.
    cluster_of, vendors_of, targets = {}, {}, {}
    for document in Dataset("train", "data/docile", cache_images=CachingConfig.OFF):
        fields = document.annotation.fields
        cluster_of[document.docid] = document.annotation.cluster_id
        vendors_of[document.docid] = {core(f.text) for f in fields
                                      if f.fieldtype == "vendor_name" and (f.text or "").strip()}
        i = document.docid
        if i not in gold or gold[i]["vendor"]:
            continue
        predicted = (parse_prediction(preds.get(i, "")) or {}).get("vendor")
        if not predicted:
            continue
        other = {}
        for f in fields:
            if f.fieldtype and f.fieldtype != "vendor_name" and (f.text or "").strip():
                other.setdefault(f.fieldtype, []).append(f.text)
        if classify_unlabelled(predicted, other, ocr[i]) != "in_ocr_unlabelled":
            continue

        vendor_fields = sorted({t for t in other if t.startswith("vendor_")})
        box, page = None, None
        for p in range(document.page_count):
            words = [(w.text or "", Box(w.bbox.left, w.bbox.top, w.bbox.right, w.bbox.bottom))
                     for w in document.ocr.get_all_words(p)]
            box = locate_name(predicted, words)
            if box:
                page = p
                break
        if box is None:
            position = "name_not_located"
        else:
            blocks = lambda pick: [Box(f.bbox.left, f.bbox.top, f.bbox.right, f.bbox.bottom)
                                   for f in fields if f.page == page and f.fieldtype and pick(f.fieldtype)]
            position = position_verdict(
                box, blocks(lambda t: t == "vendor_address"),
                blocks(lambda t: t.startswith("customer_") and t.endswith("address")))
        targets[i] = {"core": core(predicted), "vendor_fields": vendor_fields, "position": position}

    by_cluster = {}
    for i, c in cluster_of.items():
        by_cluster.setdefault(c, []).append(i)

    rows = []
    for part, keep in (("all", lambda i: True), ("unseen", lambda i: i in unseen),
                       ("seen", lambda i: i not in unseen)):
        counts = Counter()
        for i, t in targets.items():
            if not keep(i):
                continue
            others = [vendors_of[j] for j in by_cluster[cluster_of[i]] if j != i]
            layout = layout_verdict(t["core"], others)
            fields_verdict = "other_vendor_fields" if t["vendor_fields"] else "no_vendor_fields"
            counts["n"] += 1
            counts[f"layout/{layout}"] += 1
            counts[f"fields/{fields_verdict}"] += 1
            counts[f"position/{t['position']}"] += 1
            for v in t["vendor_fields"]:
                counts[f"fields/has/{v}"] += 1
            if layout == "same_name_labelled_elsewhere":
                verdict = "likely_missing_label"
            elif t["position"] == "next_to_vendor_address":
                verdict = "likely_missing_label"
            elif t["position"] == "next_to_customer_address" or layout == "layout_labels_other_vendor":
                verdict = "likely_not_vendor"
            else:
                verdict = "unclear"
            counts[f"verdict/{verdict}"] += 1
        row = {"model": name, "part": part, **dict(sorted(counts.items()))}
        rows.append(row)
        print(json.dumps(row))
    with open(Path("logs") / f"vendor_checks_dev_{name}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    run_counts_only(main)
