"""Real invoices with gross total and amount due as separate, defined fields.

usage: python scripts/real_pilot_both.py build | lock | score [FOLDER]   (default data/real_pilot)
  build: pilot.jsonl + gold.jsonl -> pilot_both.jsonl, gold_both.jsonl (same redacted text, new instructions)
  lock:  the final test's build: gold straight from labels.json, which already holds both amounts
  score: preds_both_ARM.jsonl for untuned, run5 and claude; prints counts only
The pilot's "total" label is the amount due. The gross label is the printed "Gross Total" when there is one,
else the same amount.
"""
import json
import re
import sys
from pathlib import Path

from date_check import date_needs_review
from heldout_score import read, sign_test
from invoice_extract import _outcome, normalize_amount, parse_prediction
from invoice_extract import NORMALIZERS

ROOT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/real_pilot")
FIELDS = ["vendor", "invoice_number", "date", "gross_total", "amount_due"]
PROMPT = (
    "Extract invoice fields from the OCR text. Reply with JSON only, with exactly these keys: "
    "vendor, invoice_number, date, gross_total, amount_due, currency. Copy vendor, invoice_number, date, "
    "gross_total and amount_due exactly as printed. gross_total is the full price before any agency "
    "commission is taken off. amount_due is what the payer owes on this invoice after any commission is "
    "taken off. If the document shows only one total, use it for both. currency is the ISO 4217 code "
    "(for example USD). Use null for any field the document does not show."
)
NORMALIZERS.setdefault("gross_total", normalize_amount)
NORMALIZERS.setdefault("amount_due", normalize_amount)


def build():
    golds = {r["id"]: r["gold"] for r in read(ROOT / "gold.jsonl")}
    rows, both = [], []
    for row in read(ROOT / "pilot.jsonl"):
        text, gold = row["messages"][1]["content"], golds[row["id"]]
        printed = re.findall(r"Gross Total\s*\$([\d,.]+)", text)
        amounts = {"gross_total": printed or gold["total"], "amount_due": gold["total"]}
        both.append({"id": row["id"], "gold": {k: v for k, v in gold.items() if k != "total"} | amounts})
        rows.append({"id": row["id"], "messages": [{"role": "system", "content": PROMPT}, row["messages"][1]]})
    write(rows, both)
    print(len(rows), "invoices;", sum(g["gold"]["gross_total"] != g["gold"]["amount_due"] for g in both), "with two amounts")


def lock():
    labels = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
    rows, both = [], []
    for row in read(ROOT / "pilot.jsonl"):
        both.append({"id": row["id"], "gold": labels[row["id"]]})
        rows.append({"id": row["id"], "messages": [{"role": "system", "content": PROMPT}, row["messages"][1]]})
    write(rows, both)
    print(len(rows), "invoices;", sum(g["gold"]["gross_total"] != g["gold"]["amount_due"] for g in both), "with two amounts")


def write(rows, both):
    for name, data in (("pilot_both", rows), ("gold_both", both)):
        (ROOT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")


def is_tv(doc_id):
    return doc_id.startswith("fcc-") or doc_id.startswith("test-") and int(doc_id[5:]) >= 54


def score():
    gold = {r["id"]: r["gold"] for r in read(ROOT / "gold_both.jsonl")}
    text = {r["id"]: r["messages"][1]["content"] for r in read(ROOT / "pilot_both.jsonl")}
    results = {}
    for arm in ("untuned", "run5", "claude"):
        answers = {r["id"]: parse_prediction(r["output"]) for r in read(ROOT / f"preds_both_{arm}.jsonl")}
        assert set(answers) == set(gold), arm
        got = {i: {f: _outcome(f, (answers[i] or {}).get(f), gold[i][f]) == "correct" for f in FIELDS} for i in gold}
        results[arm] = {i: all(v.values()) for i, v in got.items()}
        for name, keep in (("all", lambda i: True), ("district", lambda i: not is_tv(i)), ("tv", is_tv)):
            ids = [i for i in gold if keep(i)]
            print(arm, name, f"{sum(results[arm][i] for i in ids)}/{len(ids)} all five",
                  {f: sum(got[i][f] for i in ids) for f in FIELDS})
        keys = {tuple(a) if a else None for a in answers.values()}
        print("  answer keys used:", keys)
        dated = [i for i in gold if (answers[i] or {}).get("date")]
        flagged = [i for i in dated if date_needs_review(answers[i]["date"], text[i])]
        wrong = [i for i in dated if not got[i]["date"]]
        print(f"  date check: {len(wrong)} wrong dates, {len(set(flagged) & set(wrong))} flagged; "
              f"{len(set(flagged) - set(wrong))} right dates flagged")
        for i, v in got.items():
            for f in FIELDS:
                if not v[f]:
                    print("  ", i, f, gold[i][f], "| got", (answers[i] or {}).get(f))
    for a, b in (("run5", "untuned"), ("claude", "run5"), ("claude", "untuned")):
        wins = [sum(results[x][i] and not results[y][i] for i in gold) for x, y in ((a, b), (b, a))]
        print(f"{a} only {wins[0]}, {b} only {wins[1]}, p={sign_test(*wins)}")


if __name__ == "__main__":
    {"build": build, "lock": lock, "score": score}[sys.argv[1]]()
