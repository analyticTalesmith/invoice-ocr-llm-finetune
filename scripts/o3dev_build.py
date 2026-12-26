"""Run 3 training data: 03's dev-split invoices in column-aware text (synthetic, shareable).

Three templates are held aside to pick the epoch, so the held-out test set is never used for tuning:
  train_fit.jsonl  13 templates  (training)
  dev.jsonl        clean-05, muddled-06, typical-05  (dev loss and epoch choice), with dev_gold.jsonl
Labels follow the same rules as the held-out set (currency null unless printed). Prints counts only.

usage: python scripts/o3dev_build.py   -> data/o3dev/
"""
import json
from collections import Counter
from pathlib import Path

from pilot_build import V1, shared_example, write

OUT = Path("data/o3dev")
HELD_ASIDE = {"clean-05", "muddled-06", "typical-05"}


def main():
    from doctr.models import ocr_predictor
    import torch

    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    dev = [t for t in truths if t["split"] == "dev"]
    model = ocr_predictor(pretrained=True).to(torch.device("cuda:0"))
    train, held, held_gold = [], [], []
    for n, truth in enumerate(dev, 1):
        example, gold = shared_example(model, truth, "columns")
        if truth["template_id"] in HELD_ASIDE:
            held.append(example)
            held_gold.append(gold)
        else:
            train.append(example)
        if n % 100 == 0:
            print(json.dumps({"done": n, "of": len(dev)}), flush=True)
    write(OUT / "train_fit.jsonl", train)
    write(OUT / "dev.jsonl", held)
    write(OUT / "dev_gold.jsonl", held_gold)
    print(json.dumps({"train": len(train), "dev": len(held),
                      "dev_templates": dict(Counter(g["template_id"] for g in held_gold))}))


if __name__ == "__main__":
    main()
