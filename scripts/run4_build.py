"""Run 4 data: run 3's 03 dev data minus every invoice that mentions one of five held-out vendors.

Vendor choice is fixed by rule, before any result: the 12 vendors with 20+ held-out invoices, sorted,
every other one starting with the first. An invoice is dropped if its OCR text or its answer contains
the vendor's distinctive first word, so the names never appear in training at all.
Writes data/o3dev_vd/train_fit.jsonl and dev.jsonl, and data/heldout/vendor_disjoint_ids.json.
"""
import json
from collections import Counter
from pathlib import Path

SRC, OUT, H = Path("data/o3dev"), Path("data/o3dev_vd"), Path("data/heldout")


def read(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    golds = read(H / "heldout_gold.jsonl")
    counts = Counter(g["gold"]["vendor"][0] for g in golds if g["gold"]["vendor"])
    big = sorted(v for v, n in counts.items() if n >= 20)
    held = big[0::2][:5]
    keys = [v.split()[0].lower() for v in held]
    OUT.mkdir(exist_ok=True)
    report = {"held_vendors": held}
    for name in ("train_fit.jsonl", "dev.jsonl"):
        rows = read(SRC / name)
        kept = [r for r in rows if not any(k in json.dumps(r["messages"]).lower() for k in keys)]
        (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        report[name] = {"before": len(rows), "after": len(kept)}
    test_ids = [g["id"] for g in golds if g["gold"]["vendor"] and g["gold"]["vendor"][0] in held]
    (H / "vendor_disjoint_ids.json").write_text(json.dumps({"vendors": held, "ids": test_ids}, indent=1), encoding="utf-8")
    report["test_invoices"] = len(test_ids)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
