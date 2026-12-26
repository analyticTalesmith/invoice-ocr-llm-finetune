"""Full shared test set: every 03 heldout_template invoice except the 10 used in the pilot.
OCR by DocTR, labels by the same rules as the pilot (currency null unless printed). Prints counts only.
03's invoices are synthetic and may go to Claude.

usage: python scripts/heldout_build.py [rows|columns]
  rows    -> data/heldout/heldout{,_gold}.jsonl
  columns -> data/heldout/heldout_v2.jsonl (column-aware text, same invoices and gold)
"""
import json
import sys
from collections import Counter
from pathlib import Path

from pilot_build import V1, read, shared_example, write

OUT = Path("data/heldout")


def main():
    from doctr.models import ocr_predictor
    import torch

    pilot_ids = {g["id"] for g in read(Path("data/pilot/shared_gold.jsonl"))}
    truths = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(V1.glob("inv-*.json"))]
    held = [t for t in truths if t["split"] == "heldout_template" and t["id"] not in pilot_ids]
    layout = sys.argv[1] if len(sys.argv) > 1 else "rows"
    suffix = "" if layout == "rows" else "_v2"
    model = ocr_predictor(pretrained=True).to(torch.device("cuda:0"))
    examples, golds = [], []
    for n, truth in enumerate(held, 1):
        example, gold = shared_example(model, truth, layout)
        examples.append(example)
        golds.append(gold)
        if n % 50 == 0:
            print(json.dumps({"done": n, "of": len(held)}), flush=True)
    write(OUT / f"heldout{suffix}.jsonl", examples)
    if layout == "rows":
        write(OUT / "heldout_gold.jsonl", golds)
    print(json.dumps({"set": f"heldout_03_{layout}", "n": len(held), "excluded_pilot": len(pilot_ids),
                      "templates": dict(Counter(t["template_id"] for t in held)),
                      "currency_null": sum(not g["gold"]["currency"] for g in golds)}))


if __name__ == "__main__":
    main()
