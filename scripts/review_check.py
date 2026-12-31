"""Decide which extracted fields a person should check before anyone relies on them.

A field needs review when it is blank or when the invoice text doesn't print it. The same rule keeps
training labels honest: an answer OCR lost becomes null, so the model learns to leave it for a person.
Passing means only that the value is on the page. It can still be the wrong name, date or amount.
"""
import re

from date_check import date_needs_review
from invoice_extract import normalize_amount

FIELDS = ["vendor", "invoice_number", "date", "gross_total", "amount_due"]


def fields_to_review(answer, text):
    """The fields of one extracted invoice to send to a person, in FIELDS order."""
    return [f for f in FIELDS if not _printed(f, (answer or {}).get(f), text)]


def readable_labels(labels, text):
    """Training labels for this text: unreadable answers become null.

    A garbled vendor falls back to the first other fair name in `vendor_also` that the text shows,
    skipping names the page cut off mid-word.
    """
    kept = {k: v for k, v in labels.items() if k != "vendor_also"}
    for field in FIELDS:
        if not _printed(field, kept[field], text):
            kept[field] = None
    if kept["vendor"] is None:
        whole = [name for name in labels["vendor_also"] if not _cut_short(name, labels["vendor"])]
        kept["vendor"] = next((name for name in whole if _printed("vendor", name, text)), None)
    return kept


def _cut_short(name, full):
    return full.startswith(name) and name[-1:].isalnum() and full[len(name):len(name) + 1].isalnum()


def _printed(field, value, text):
    value = "" if value is None else str(value).strip()
    if field == "date":
        return not date_needs_review(value, text)
    if field in ("gross_total", "amount_due"):
        amount = normalize_amount(value) if value else None
        return amount is not None and amount in {normalize_amount(m) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    words = re.findall(r"[^\W_]+", value)
    return bool(words) and re.search(r"(?<![^\W_])" + r"[\W_]*".join(map(re.escape, words)) + r"(?![^\W_])", text, re.IGNORECASE) is not None
