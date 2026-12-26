"""Run 6 data: run 5's tree-text data minus every invoice that mentions one of run 4's five
held-out vendors (data/heldout/vendor_disjoint_ids.json), by the same rule as scripts/run4_build.py:
an invoice is dropped if its text or answer contains the vendor's distinctive first word.
Also writes the 115 vendor-disjoint held-out invoices in tree text. Prints counts only.

usage: python scripts/run6_build.py   -> data/o3dev_tree_vd/, data/heldout/heldout_v3_vd.jsonl
"""
import json
from pathlib import Path

from run4_build import read

SRC, OUT, H = Path("data/o3dev_tree"), Path("data/o3dev_tree_vd"), Path("data/heldout")


def main():
    held = json.loads((H / "vendor_disjoint_ids.json").read_text(encoding="utf-8"))
    keys = [v.split()[0].lower() for v in held["vendors"]]
    OUT.mkdir(exist_ok=True)
    report = {}
    for name in ("train_fit.jsonl", "dev.jsonl"):
        rows = read(SRC / name)
        kept = [r for r in rows if not any(k in json.dumps(r["messages"]).lower() for k in keys)]
        (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        report[name] = {"before": len(rows), "after": len(kept)}
    gold = read(SRC / "dev_gold.jsonl")
    dev_ids = {r["id"] for r in read(OUT / "dev.jsonl")}
    (OUT / "dev_gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold if g["id"] in dev_ids), encoding="utf-8")
    ids = set(held["ids"])
    test = [r for r in read(H / "heldout_v3.jsonl") if r["id"] in ids]
    (H / "heldout_v3_vd.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test), encoding="utf-8")
    report["test"] = len(test)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
