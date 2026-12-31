"""Turn a rendered and OCRed folder of part 2 invoices into training rows.

usage: python scripts/gen2_dataset.py FOLDER OUT.jsonl
Reads FOLDER/labels.json and FOLDER/ocr/*.json. An answer OCR lost becomes null, blank vendors are capped
at 2% of rows, and rows the trainer would cut off are left out, since the cut would remove the answer.
Prints counts only.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from invoice_extract import Separator, Word, serialize_pages
from review_check import FIELDS, readable_labels

MAX_TOKENS = 4096  # the length the training script cuts examples at
BLANK_VENDORS = 0.02


def page_text(pages):
    return serialize_pages([[Word(*w) for w in p["words"]] for p in pages], "tree",
                           [[Separator(*s) for s in p["separators"]] for p in pages])


def training_row(name, labels, text):
    from real_pilot_both import PROMPT
    wanted = FIELDS + ["currency"]
    readable = readable_labels({k: labels[k] for k in wanted + ["vendor_also"]}, text)
    return {"id": name, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text},
                                     {"role": "assistant", "content": json.dumps({k: readable[k] for k in wanted}, ensure_ascii=False)}]}


def _blank_vendor(row):
    return json.loads(row["messages"][2]["content"])["vendor"] is None


def cap_blank_vendors(rows, rng):
    """Drop random blank-vendor rows until they are at most 2% of what is left."""
    blank = [r["id"] for r in rows if _blank_vendor(r)]
    allowed = int(BLANK_VENDORS * (len(rows) - len(blank)) / (1 - BLANK_VENDORS))
    dropped = set(rng.sample(blank, max(0, len(blank) - allowed)))
    return [r for r in rows if r["id"] not in dropped]


def fits(row, count_tokens):
    return count_tokens(row["messages"]) <= MAX_TOKENS


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    rows = [training_row(k, v, page_text(json.loads((folder / "ocr" / f"{k}.json").read_text(encoding="utf-8")))) for k, v in labels.items()]
    whole = [r for r in rows if fits(r, lambda m: len(tokenizer.apply_chat_template(m, tokenize=True, return_dict=True)["input_ids"]))]
    kept = cap_blank_vendors(whole, random.Random(0))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    answers = [json.loads(r["messages"][2]["content"]) for r in kept]
    print(json.dumps({"invoices": len(rows), "too_long": len(rows) - len(whole), "blank_vendor_dropped": len(whole) - len(kept), "rows": len(kept),
                      "null_answers": {f: sum(a[f] is None for a in answers) for f in FIELDS},
                      "kinds": Counter(labels[r["id"]]["kind"] for r in kept)}))


if __name__ == "__main__":
    main()
