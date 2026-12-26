"""Toy invoice-extraction data: synthetic OCR-like text -> JSON fields.

Not 03's generator; just enough examples to prove the training loop runs.
"""
import json
import random
from pathlib import Path

VENDORS = ["Acme Supply Co", "Northwind Traders", "Blue Harbor LLC", "Pinecrest Labs",
           "Redline Logistics", "Oakfield Paper", "Summit Office", "Granite Tools Inc"]
LAYOUTS = [
    "INVOICE\n{vendor}\nInvoice No: {num}\nDate: {date}\nBill To: {customer}\n"
    "Subtotal {sub}\nTax {tax}\nTOTAL DUE {total} {cur}",
    "{vendor} -- TAX INVOICE\nNo. {num}    Issued {date}\nCustomer: {customer}\n"
    "Net: {sub} {cur}\nVAT: {tax}\nAmount payable: {total}",
    "Bill from {vendor}\nRef #{num}\n{date}\nTo {customer}\nItems total ....... {sub}\n"
    "Sales tax ......... {tax}\nGrand total ....... {cur} {total}",
]
CUSTOMERS = ["Jane Doe", "Contoso Ltd", "Fabrikam Corp", "Tailspin Toys", "Wide World Importers"]
SYSTEM = ("Extract invoice fields from the OCR text. Reply with JSON only, keys: "
          "vendor, invoice_number, date, total, currency.")


def example(rng: random.Random) -> dict:
    sub = round(rng.uniform(20, 5000), 2)
    tax = round(sub * rng.choice([0.0, 0.05, 0.08, 0.2]), 2)
    total = round(sub + tax, 2)
    fields = {
        "vendor": rng.choice(VENDORS),
        "invoice_number": f"INV-{rng.randint(1000, 99999)}",
        "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "total": f"{total:.2f}",
        "currency": rng.choice(["USD", "EUR", "GBP"]),
    }
    text = rng.choice(LAYOUTS).format(
        vendor=fields["vendor"], num=fields["invoice_number"], date=fields["date"],
        customer=rng.choice(CUSTOMERS), sub=f"{sub:.2f}", tax=f"{tax:.2f}",
        total=fields["total"], cur=fields["currency"])
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
        {"role": "assistant", "content": json.dumps(fields)},
    ]}


if __name__ == "__main__":
    rng = random.Random(6)
    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    for name, n in [("train", 48), ("test", 5)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps(example(rng)) + "\n")
    print("wrote", out)
