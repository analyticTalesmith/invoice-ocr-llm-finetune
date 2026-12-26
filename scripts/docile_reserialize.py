"""Run-2 inputs: the same DocILE documents, split and targets as run 1, with the column-aware layout.

Reads data/docile/derived/{train,val,train_fit,dev}.jsonl for their ids and targets and writes the
same files to data/docile/derived_v2/ with only the user message (the OCR text) re-serialized.
Gold files and dev_split.json are copied unchanged. Prints counts and rates only.
"""
import json
import shutil
from pathlib import Path

from docile.dataset import CachingConfig, Dataset
from transformers import AutoTokenizer

from docile_build import document_words
from invoice_extract import serialize_pages

DATA_DIR = Path("data/docile")
V1, V2 = DATA_DIR / "derived", DATA_DIR / "derived_v2"
MAX_TOKENS = 4096


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    V2.mkdir(parents=True, exist_ok=True)
    texts = {}
    for split in ("train", "val"):
        for document in Dataset(split, DATA_DIR, cache_images=CachingConfig.OFF):
            texts[document.docid] = serialize_pages(document_words(document), layout="columns")

    for name in ("train", "val", "train_fit", "dev"):
        rows, changed, lengths = read(V1 / f"{name}.jsonl"), 0, []
        with open(V2 / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for row in rows:
                changed += row["messages"][1]["content"] != texts[row["id"]]
                row["messages"][1]["content"] = texts[row["id"]]
                lengths.append(len(tokenizer.apply_chat_template(row["messages"], tokenize=True,
                                                                 return_dict=True)["input_ids"]))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        lengths.sort()
        print(json.dumps({"file": name, "n": len(rows), "text_changed": round(changed / len(rows), 3),
                          "tokens_p50": lengths[len(lengths) // 2], "tokens_p99": lengths[int(len(lengths) * 0.99)],
                          "over_max": sum(t > MAX_TOKENS for t in lengths)}))
    for name in ("train_gold.jsonl", "val_gold.jsonl", "dev_gold.jsonl", "dev_split.json"):
        shutil.copy(V1 / name, V2 / name)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # type only: a message could quote document content
        print(f"failed with {type(error).__name__}")
        raise SystemExit(1)
