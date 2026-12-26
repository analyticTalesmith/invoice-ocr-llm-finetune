"""Aggregate-only profile of the local DocILE download.

DocILE may not be distributed, and that includes Claude's context. This script
therefore prints only counts, rates, length percentiles and schema names (field
types, document types, sources). It never prints document text, field values,
document ids or filenames.

Usage: uv run python scripts/docile_profile.py [DATA_DIR] [TOKENIZER_ID]
"""

import sys
from collections import Counter
from pathlib import Path

from docile.dataset import CachingConfig, Dataset
from transformers import AutoTokenizer

DATA_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "data/docile")
TOKENIZER_ID = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-4B-Instruct-2507"
SPLITS = ["train", "val", "test"]


def percentiles(values, points=(50, 90, 95, 99, 100)):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {p: ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))] for p in points}


def share(counter, total):
    return ", ".join(f"{k}={v / total:.0%}" for k, v in counter.most_common())


def page_text(document, page):
    # Rough serialization for length estimates only: OCR words in reading order.
    words = document.ocr.get_all_words(page)
    return " ".join(w.text or "" for w in words)


def profile_split(split, tokenizer):
    dataset = Dataset(split, DATA_DIR, cache_images=CachingConfig.OFF)
    n_docs = len(dataset)
    sources, doc_types, currencies, languages = Counter(), Counter(), Counter(), Counter()
    clusters = set()
    docs_with_field = Counter()
    field_instances = Counter()
    docs_with_multi = Counter()
    docs_with_any_kile = 0
    pages, words_per_doc, tokens_per_doc = [], [], []

    for document in dataset:
        ann = document.annotation
        sources[ann.source] += 1
        doc_types[ann.document_type] += 1
        currencies[ann.currency] += 1
        languages[ann.language] += 1
        clusters.add(ann.cluster_id)
        pages.append(document.page_count)

        per_type = Counter(f.fieldtype for f in ann.fields)
        if per_type:
            docs_with_any_kile += 1
        for fieldtype, count in per_type.items():
            docs_with_field[fieldtype] += 1
            field_instances[fieldtype] += count
            if count > 1:
                docs_with_multi[fieldtype] += 1

        text = "\n".join(page_text(document, p) for p in range(document.page_count))
        words_per_doc.append(len(text.split()))
        tokens_per_doc.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))

    print(f"\n=== {split}: {n_docs} documents, {sum(pages)} pages, {len(clusters)} layout clusters ===")
    print(f"pages per document: {dict(Counter(pages))}")
    print(f"source: {share(sources, n_docs)}")
    print(f"document_type: {share(doc_types, n_docs)}")
    print(f"currency: {share(currencies, n_docs)}")
    print(f"language: {share(languages, n_docs)}")
    print(f"documents with any KILE field annotated: {docs_with_any_kile}/{n_docs}")
    print(f"OCR words per document, percentiles: {percentiles(words_per_doc)}")
    print(f"OCR tokens per document ({TOKENIZER_ID}), percentiles: {percentiles(tokens_per_doc)}")
    for limit in (1024, 2048, 4096):
        fits = sum(t <= limit for t in tokens_per_doc)
        print(f"  documents with OCR text <= {limit} tokens: {fits / n_docs:.1%}")
    if docs_with_field:
        print("KILE field types: share of documents that have it | mean instances when present | share with >1 instance")
        for fieldtype, n in sorted(docs_with_field.items(), key=lambda kv: -kv[1]):
            mean = field_instances[fieldtype] / n
            multi = docs_with_multi[fieldtype] / n
            print(f"  {fieldtype:<36} {n / n_docs:6.1%} | {mean:4.2f} | {multi:6.1%}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    for split in SPLITS:
        try:
            profile_split(split, tokenizer)
        except Exception as error:  # print the error type only: a message could quote document content
            print(f"\n=== {split}: failed with {type(error).__name__} ===")


if __name__ == "__main__":
    main()
