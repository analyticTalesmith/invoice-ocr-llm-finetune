"""Score the three arms on 03's held-out templates (synthetic invoices, shareable).

usage: python scripts/heldout_score.py [--o3dev] [ARM ...]   (default: untuned tuned claude)
Reads data/heldout/preds_heldout_ARM.jsonl and data/heldout/heldout_gold.jsonl
(--o3dev: data/o3dev/preds_dev_ARM.jsonl and data/o3dev/dev_gold.jsonl, the held-aside templates).
Writes logs/heldout_scores.json (--o3dev: logs/o3dev_scores.json).
--ids FILE: score only the ids in FILE (JSON with an "ids" list); writes logs/heldout_scores_<FILE stem>.json.
--out FILE: write the report there instead. Paired counts use the four skill fields (no currency).
"""
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from invoice_extract import FIELDS, parse_prediction, score_document

H = Path("data/heldout")
SKILL_FIELDS = [f for f in FIELDS if f != "currency"]  # currency on 03 is a labelling convention


def four(score):
    return all(score["outcomes"][f] == "correct" for f in SKILL_FIELDS)


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sign_test(a_only, b_only):
    n, k = a_only + b_only, min(a_only, b_only)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else 1.0


def main():
    args = sys.argv[1:]
    o3dev = "--o3dev" in args
    ids_file = None
    if "--ids" in args:
        i = args.index("--ids")
        ids_file = Path(args[i + 1])
        del args[i:i + 2]
    out_override = None
    if "--out" in args:
        i = args.index("--out")
        out_override = args[i + 1]
        del args[i:i + 2]
    arms = [a for a in args if a != "--o3dev"] or ["untuned", "tuned", "claude"]
    base, gold_name, pred_fmt, out_path = (
        (Path("data/o3dev"), "dev_gold.jsonl", "preds_dev_{}.jsonl", "logs/o3dev_scores.json") if o3dev
        else (H, "heldout_gold.jsonl", "preds_heldout_{}.jsonl", "logs/heldout_scores.json"))
    golds = read(base / gold_name)
    if ids_file:
        keep = set(json.loads(ids_file.read_text(encoding="utf-8"))["ids"])
        golds = [g for g in golds if g["id"] in keep]
        out_path = f"logs/heldout_scores_{ids_file.stem}.json"
    out_path = out_override or out_path
    scored = {}
    report = {"n": len(golds), "arms": {}}
    for arm in arms:
        preds = {p["id"]: p["output"] for p in read(base / pred_fmt.format(arm))}
        rows = {}
        for g in golds:
            parsed = parse_prediction(preds.get(g["id"], ""))
            rows[g["id"]] = (parsed is not None, score_document(parsed, g["gold"]))
        scored[arm] = rows
        n = len(golds)
        out = {
            "answered": sum(g["id"] in preds for g in golds),
            "valid_json": round(sum(v for v, _ in rows.values()) / n, 3),
            "exact_all": round(sum(s["exact"] for _, s in rows.values()) / n, 3),
            "four_fields": round(sum(four(s) for _, s in rows.values()) / n, 3),
            "fields": {f: dict(Counter(s["outcomes"][f] for _, s in rows.values())) for f in FIELDS},
        }
        for key in ("template_id", "clarity", "scan"):
            groups = defaultdict(list)
            for g in golds:
                groups[g[key]].append(rows[g["id"]][1])
            out[f"exact_by_{key}"] = {k: f"{sum(s['exact'] for s in v)}/{len(v)}" for k, v in sorted(groups.items())}
            out[f"four_by_{key}"] = {k: f"{sum(four(s) for s in v)}/{len(v)}" for k, v in sorted(groups.items())}
        report["arms"][arm] = out
        print(json.dumps({"arm": arm, "exact_all": out["exact_all"], "four_fields": out["four_fields"],
                          "valid_json": out["valid_json"],
                          **{f: round(out["fields"][f].get("correct", 0) / n, 3) for f in FIELDS}}))
    report["paired"] = {}
    for a, b in [(x, y) for i, x in enumerate(arms) for y in arms[i + 1:]]:
        a_only = sum(four(scored[a][i][1]) and not four(scored[b][i][1]) for i in scored[a])
        b_only = sum(four(scored[b][i][1]) and not four(scored[a][i][1]) for i in scored[a])
        report["paired"][f"{a}_vs_{b}"] = {f"only_{a}": a_only, f"only_{b}": b_only,
                                           "sign_test_p": sign_test(a_only, b_only)}
    print(json.dumps(report["paired"]))
    Path(out_path).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
