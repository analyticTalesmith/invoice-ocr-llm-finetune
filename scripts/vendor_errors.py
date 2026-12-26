"""Why are vendor answers wrong? Classifies each dev vendor error and prints counts only.

DocILE may not be distributed, Claude's context included: no value, name or document id is printed.

Each vendor answer that isn't correct is put in the first category that fits:
  wrong (gold has a vendor, the answer is a different value):
    near_miss_suffix  same name once legal suffixes and punctuation are removed ("Acme Inc" / "ACME")
    longer_span       the answer contains a gold value plus extra text (address, second line)
    shorter_span      the answer is part of a gold value
    similar_spelling  character similarity >= 0.85 to a gold value (OCR noise, typos)
    other_field:<type>  the answer is another annotated field of the document (customer, ...)
    in_ocr_unlabelled the answer appears in the OCR text but matches no annotated field
    not_in_ocr/from_training  not in the OCR text, but it is a vendor in the training set (memorised)
    not_in_ocr/other  not in the OCR text and not a training vendor (rewritten or made up)
  invented (no vendor annotated, the answer is a value): other_field, in_ocr_unlabelled, not_in_ocr
  missed (vendor annotated, the answer is null): counted, plus whether the vendor is on page 1

usage: python scripts/vendor_errors.py NAME [NAME ...]   (reads data/docile/derived/preds_dev_NAME.jsonl)
"""
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from docile.dataset import CachingConfig, Dataset

from invoice_extract import normalize_text, parse_prediction, score_document

D = Path("data/docile/derived")
SUFFIXES = {"inc", "llc", "ltd", "co", "corp", "corporation", "company", "incorporated", "limited",
            "gmbh", "ag", "sa", "srl", "sro", "spa", "bv", "nv", "plc", "lp", "llp", "pc", "the"}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def core(value):
    words = re.sub(r"[^\w\s]", " ", normalize_text(value) or "").split()
    return " ".join(w for w in words if w not in SUFFIXES)


def squash(text):
    return re.sub(r"\s+", " ", normalize_text(text) or "")


def classify_wrong(pred, gold_values, other_fields, ocr):
    p, p_core = squash(pred), core(pred)
    for g in gold_values:
        if p_core and p_core == core(g):
            return "near_miss_suffix"
    for g in gold_values:
        if squash(g) and squash(g) in p:
            return "longer_span"
    for g in gold_values:
        if p and p in squash(g):
            return "shorter_span"
    for g in gold_values:
        if SequenceMatcher(None, p, squash(g)).ratio() >= 0.85:
            return "similar_spelling"
    return classify_unlabelled(pred, other_fields, ocr)


TRAIN_VENDORS = set()


def classify_unlabelled(pred, other_fields, ocr):
    p, p_core = squash(pred), core(pred)
    for fieldtype, values in sorted(other_fields.items()):
        for v in values:
            if p == squash(v) or (p_core and p_core == core(v)) or \
                    SequenceMatcher(None, p, squash(v)).ratio() >= 0.85:
                return f"other_field:{fieldtype}"
    if p and p in ocr:
        return "in_ocr_unlabelled"
    return "not_in_ocr/from_training" if p in TRAIN_VENDORS else "not_in_ocr/other"


def main():
    gold = {g["id"]: g["gold"] for g in read(D / "dev_gold.jsonl")}
    unseen = set(json.load(open(D / "dev_split.json"))["unseen"])
    fit_ids = {e["id"] for e in read(D / "train_fit.jsonl")}
    TRAIN_VENDORS.update(squash(v) for g in read(D / "train_gold.jsonl") if g["id"] in fit_ids
                         for v in g["gold"]["vendor"])
    # Predictions named v2_* came from column-layout text, so check them against that text.
    ocr_by_layout = {layout: {e["id"]: squash(e["messages"][1]["content"]) for e in read(path)}
                     for layout, path in (("v1", D / "dev.jsonl"), ("v2", D.parent / "derived_v2" / "dev.jsonl"))}

    other_fields, vendor_page = {}, {}
    for document in Dataset("train", "data/docile", cache_images=CachingConfig.OFF):
        if document.docid not in gold:
            continue
        fields = {}
        for f in document.annotation.fields:
            if f.fieldtype and f.fieldtype != "vendor_name" and (f.text or "").strip():
                fields.setdefault(f.fieldtype, []).append(f.text)
        other_fields[document.docid] = fields
        pages = [f.page for f in document.annotation.fields if f.fieldtype == "vendor_name"]
        vendor_page[document.docid] = min(pages) if pages else None
    print(json.dumps({"dev_docs": len(gold), "annotations_found": len(other_fields)}))

    for name in sys.argv[1:]:
        preds = {p["id"]: p["output"] for p in read(D / f"preds_dev_{name}.jsonl")}
        ocr = ocr_by_layout["v2" if name.startswith("v2_") else "v1"]
        for part, ids in (("all", list(gold)), ("unseen", [i for i in gold if i in unseen]),
                          ("seen", [i for i in gold if i not in unseen])):
            counts = Counter()
            for i in ids:
                parsed = parse_prediction(preds.get(i, ""))
                outcome = score_document(parsed, gold[i])["outcomes"]["vendor"]
                counts[outcome] += 1
                if outcome == "wrong":
                    counts["wrong/" + classify_wrong(str(parsed["vendor"]), gold[i]["vendor"],
                                                     other_fields[i], ocr[i])] += 1
                elif outcome == "invented":
                    counts["invented/" + classify_unlabelled(str(parsed["vendor"]),
                                                             other_fields[i], ocr[i])] += 1
                elif outcome == "missed":
                    counts["missed/vendor_on_page_1" if vendor_page[i] == 0 else "missed/vendor_later"] += 1
            print(json.dumps({"model": name, "part": part, "n": len(ids), **dict(sorted(counts.items()))}))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # type only: a message could quote document content
        print(f"failed with {type(error).__name__}")
        sys.exit(1)
