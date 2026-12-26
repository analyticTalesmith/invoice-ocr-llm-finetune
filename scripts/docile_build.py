"""Build 06 training and validation sets from the local DocILE download.

DocILE may not be distributed, and that includes Claude's context. Outputs are written under
data/docile/derived/ (the same no-distribution rule applies there), and this script prints only
counts, rates and percentiles.

Outputs:
  train.jsonl     chat examples (system, user = serialized OCR, assistant = target JSON)
  val.jsonl       the same, for the validation split (all documents, including long ones)
  train_gold.jsonl, val_gold.jsonl  {"id", "gold": {field: [accepted printed values]}} for scoring

Usage: uv run python scripts/docile_build.py [DATA_DIR] [MAX_TOKENS] [TOKENIZER_ID]
"""

import json
import sys
from collections import Counter
from pathlib import Path

from docile.dataset import CachingConfig, Dataset
from transformers import AutoTokenizer

from invoice_extract import FIELDS, SYSTEM_PROMPT, Word, normalize_amount, normalize_date, serialize_pages

DATA_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "data/docile")
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
TOKENIZER_ID = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3-4B-Instruct-2507"
OUT_DIR = DATA_DIR / "derived"

FIELDTYPE_FOR = {
    "vendor": "vendor_name",
    "invoice_number": "document_id",
    "date": "date_issue",
    "total": "amount_total_gross",
}


def document_words(document):
    pages = []
    for page in range(document.page_count):
        pages.append([
            Word(w.text or "", w.bbox.left, w.bbox.top, w.bbox.right, w.bbox.bottom)
            for w in document.ocr.get_all_words(page)
            if (w.text or "").strip()
        ])
    return pages


def gold_values(annotation):
    """Field -> accepted printed values, in reading order (page, top, left)."""
    gold = {}
    for field, fieldtype in FIELDTYPE_FOR.items():
        instances = sorted(
            (f for f in annotation.fields if f.fieldtype == fieldtype and (f.text or "").strip()),
            key=lambda f: (f.page, f.bbox.top, f.bbox.left),
        )
        values = []
        for f in instances:
            if f.text not in values:
                values.append(f.text)
        gold[field] = values
    gold["currency"] = [] if annotation.currency == "other" else [annotation.currency.upper()]
    return gold


def target_json(gold):
    # Training target: the first instance in reading order, or null.
    return json.dumps({field: (gold[field][0] if gold[field] else None) for field in FIELDS},
                      ensure_ascii=False)


def percentiles(values, points=(50, 90, 99, 100)):
    ordered = sorted(values)
    return {p: ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))] for p in points}


def build(split, tokenizer, keep_long):
    dataset = Dataset(split, DATA_DIR, cache_images=CachingConfig.OFF)
    examples, golds, lengths = [], [], []
    nulls, parsed, attempted = Counter(), Counter(), Counter()
    dropped = 0
    for document in dataset:
        gold = gold_values(document.annotation)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": serialize_pages(document_words(document))},
            {"role": "assistant", "content": target_json(gold)},
        ]
        n_tokens = len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"])
        lengths.append(n_tokens)
        if n_tokens > MAX_TOKENS and not keep_long:
            dropped += 1
            continue
        examples.append({"id": document.docid, "messages": messages})
        golds.append({"id": document.docid, "gold": gold})
        for field in FIELDS:
            if not gold[field]:
                nulls[field] += 1
        for field, normalize in (("date", normalize_date), ("total", normalize_amount)):
            for value in gold[field]:
                attempted[field] += 1
                parsed[field] += normalize(value) is not None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{split}.jsonl", "w", encoding="utf-8") as out:
        for example in examples:
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    with open(OUT_DIR / f"{split}_gold.jsonl", "w", encoding="utf-8") as out:
        for gold in golds:
            out.write(json.dumps(gold, ensure_ascii=False) + "\n")

    n = len(examples)
    over = sum(t > MAX_TOKENS for t in lengths)
    print(f"\n=== {split}: wrote {n} examples ({dropped} dropped, {over} over {MAX_TOKENS} tokens) ===")
    print(f"tokens per example incl. chat template, percentiles: {percentiles(lengths)}")
    print("null targets: " + ", ".join(f"{f}={nulls[f] / n:.1%}" for f in FIELDS))
    print("gold values that normalise: " + ", ".join(
        f"{f}={parsed[f] / attempted[f]:.1%} of {attempted[f]}" for f in ("date", "total")))
    exact_variants = sum(len(g["gold"]["vendor"]) > 1 for g in golds)
    print(f"documents with more than one accepted vendor value: {exact_variants / n:.1%}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    for split, keep_long in (("train", False), ("val", True)):
        try:
            build(split, tokenizer, keep_long)
        except Exception as error:  # type only: a message could quote document content
            print(f"\n=== {split}: failed with {type(error).__name__} ===")


if __name__ == "__main__":
    main()
