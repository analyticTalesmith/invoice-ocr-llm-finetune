"""Pilot sets: 10 invoices from each test set, in the training prompt format. Prints counts only.

  DocILE dev  -> data/docile/derived/pilot_dev{,_gold}.jsonl  (5 unseen-layout + 5 seen-layout)
  DocILE val  -> data/docile/derived/pilot_val{,_gold}.jsonl  (random 10)
  03 shared   -> data/pilot/shared{,_gold}.jsonl  (heldout_template invoices from 03's v1-full corpus,
                 one per clarity x scan cell plus one more; OCR by DocTR, as DocILE's was)

DocILE outputs stay under data/docile/ (no distribution). 03's invoices are synthetic and may go to Claude.
"""
import json
import random
import re
from pathlib import Path

from counts_only import run_counts_only
from invoice_extract import FIELDS, SYSTEM_PROMPT, Word, serialize_pages

SEED = 0
D = Path("data/docile/derived")
V1 = Path("../invoice-processing/.cache/v1-full")
OUT_SHARED = Path("data/pilot")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def docile_pilot(split, ids):
    examples = {e["id"]: e for e in read(D / f"{split}.jsonl")}
    gold = {g["id"]: g for g in read(D / f"{split}_gold.jsonl")}
    write(D / f"pilot_{split}.jsonl", [examples[i] for i in ids])
    write(D / f"pilot_{split}_gold.jsonl", [gold[i] for i in ids])
    print(json.dumps({"set": f"docile_{split}", "n": len(ids)}))


CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£"}


def currency_printed(code, html):
    """Our labelling rule: currency is null unless the page prints its code or symbol."""
    text = re.sub(r"<[^>]*>", " ", html)
    return bool(code) and (code in text or CURRENCY_SYMBOLS.get(code, code) in text)


def shared_gold(truth, html):
    printed = truth["printed_fields"]
    total = printed.get("total_cents")
    values = {
        "vendor": printed.get("vendor_name"),
        "invoice_number": printed.get("invoice_number"),
        "date": printed.get("issue_date"),
        "total": None if total is None else f"{total / 100:.2f}",
        "currency": printed.get("currency") if currency_printed(printed.get("currency"), html) else None,
    }
    return {f: ([values[f]] if values[f] else []) for f in FIELDS}


def doctr_pages(model, pdf_path):
    """DocTR words per page, in relative coordinates, the way DocILE's OCR was made."""
    from doctr.io import DocumentFile
    export = model(DocumentFile.from_pdf(pdf_path.read_bytes())).export()
    pages = []
    for page in export["pages"]:
        words = []
        for block in page["blocks"]:
            for line in block["lines"]:
                for w in line["words"]:
                    (x0, y0), (x1, y1) = w["geometry"]
                    if w["value"].strip():
                        words.append(Word(w["value"], x0, y0, x1, y1))
        pages.append(words)
    return pages


def shared_example(model, truth, layout="rows"):
    """One 03 invoice as a prompt example, plus its gold record."""
    pages = doctr_pages(model, V1 / f"{truth['id']}.pdf")
    gold = shared_gold(truth, (V1 / f"{truth['id']}.html").read_text(encoding="utf-8"))
    example = {"id": truth["id"], "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": serialize_pages(pages, layout=layout)},
        {"role": "assistant", "content": json.dumps({f: (gold[f][0] if gold[f] else None) for f in FIELDS})},
    ]}
    return example, {"id": truth["id"], "gold": gold, "clarity": truth["clarity"], "scan": truth["scan"],
                     "template_id": truth["template_id"]}


def shared_pilot():
    from doctr.models import ocr_predictor
    import torch

    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    held = [t for t in truths if t["split"] == "heldout_template"]
    rng = random.Random(SEED)
    chosen = []
    for clarity in ("clean", "typical", "muddled"):
        for scan in ("none", "light", "heavy"):
            chosen.append(rng.choice([t for t in held if (t["clarity"], t["scan"]) == (clarity, scan)]))
    chosen.append(rng.choice([t for t in held if t not in chosen]))

    model = ocr_predictor(pretrained=True).to(torch.device("cuda:0"))
    examples, golds = [], []
    for truth in chosen:
        example, gold = shared_example(model, truth)
        examples.append(example)
        golds.append(gold)
    write(OUT_SHARED / "shared.jsonl", examples)
    write(OUT_SHARED / "shared_gold.jsonl", golds)
    print(json.dumps({"set": "shared_03_heldout_template", "n": len(chosen),
                      "templates": sorted({t["template_id"] for t in chosen})}))


def main():
    rng = random.Random(SEED)
    split = json.load(open(D / "dev_split.json"))
    docile_pilot("dev", rng.sample(sorted(split["unseen"]), 5) + rng.sample(sorted(split["seen"]), 5))
    docile_pilot("val", rng.sample(sorted(e["id"] for e in read(D / "val_gold.jsonl")), 10))
    shared_pilot()


if __name__ == "__main__":
    run_counts_only(main)
