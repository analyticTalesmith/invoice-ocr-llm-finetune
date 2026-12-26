"""Rules-only baseline: invoice fields from OCR text with patterns and positions, no model.

The rung below every model on the ladder: what OCR plus hand-written rules gets without a language
model. Rules are generic (common invoice labels, the first name-like line for the vendor) and were
designed on 03's dev invoices only.
  - invoice number: the value after an invoice/document/reference/"No." label, on the same or next
    line, else the first id-shaped token; purchase-order numbers, dates and phone numbers are skipped.
  - date: the date after an issue-date label; due, pay-by, sent and received dates are skipped.
  - total: the amount after the strongest total label (amount due > total due > total).
  - vendor: the first line near the top that reads like a name (not a label, address, phone or
    monogram, and not the name after a "Bill to"/"Ship to" label), joined with the next line when
    that line is only a business suffix ("Co.").
  - currency: an ISO code or a currency symbol in the text, else null.
Values are returned as printed; the scorer normalises them.

usage: python scripts/rules_baseline.py IN.jsonl OUT.jsonl
  IN rows are {"id", "messages"} (the OCR text is the user message); OUT rows are {"id", "output"}.
"""
import json
import re
import sys

MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE = re.compile(
    rf"\b(\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{1,2}}-{MONTHS}-\d{{2,4}}"
    rf"|{MONTHS}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{MONTHS},?\s+\d{{4}})", re.IGNORECASE)
# An amount with cents; a minus before or after the currency sign; OCR's "2,444-53" read as 2,444.53.
AMOUNT = re.compile(r"(?<![\w.,\-])(-)?\s?[$€£]?\s?(-)?(\d{1,3}(?:,\d{3})+|\d+)[.\-](\d{2})(?![\d\-])")
INVOICE_ID = re.compile(r"\b([A-Z0-9][A-Z0-9]*(?:[-/][A-Z0-9]+)*)\b")

NUMBER_LABELS = [  # strongest first
    re.compile(r"\b(?:invoice|inv)\.?\s*(?:no\.?|number|num\.?|#)?\s*[:#]?\s*", re.IGNORECASE),
    re.compile(r"\b(?:document|doc)\.?\s*(?:no\.?|number|#)?\s*[:#]?\s*", re.IGNORECASE),
    re.compile(r"\b(?:ref|reference)\.?\s*(?:no\.?|#)?\s*[:#]?\s*", re.IGNORECASE),
    re.compile(r"\bNo\.\s*"),
]
ID_SHAPED = re.compile(r"\b(?!PO)([A-Z]{2,5}-?\d{4,7})\b")  # fallback: the first id-shaped token
ISSUE_LABEL = re.compile(r"\b(?:invoice date|date of issue|issue date|issued(?: on)?|dated|date)\b", re.IGNORECASE)
OTHER_DATE = re.compile(r"\b(?:due|pay by|payable by|sent|received|rec'd|delivery|delivered|dispatch(?:ed)?|ship(?:ped)?|"
                        r"period|order)\b",
                        re.IGNORECASE)
TOTAL_LABELS = [  # strongest first
    re.compile(r"\b(?:amount (?:now )?due|balance due|total due|please pay|pay this amount|amount payable)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:invoice total|grand total|total amount|total)\b", re.IGNORECASE),
]
NOT_TOTAL = re.compile(r"\b(?:subtotal|sub-total|sub total)\b", re.IGNORECASE)
NOT_A_NAME = re.compile(
    r"\b(?:invoice|statement|receipt|bill(?:ed)? to|sold to|ship(?:ping)? to|customer|date|due|page|tax|"
    r"total|amount|terms|phone|tel|email|fax|www|http)\b|@|\d", re.IGNORECASE)
RECIPIENT = re.compile(r"\b(?:bill\w*|sold|ship\w*|deliver\w*)\W{0,2}\s*to\b|\bcustomer\b", re.IGNORECASE)
PHONE = re.compile(r"^\d{3}-\d{4}$")
SUFFIXES = {"co", "co.", "inc", "inc.", "llc", "ltd", "ltd.", "corp", "corp.", "company", "gmbh", "plc", "lp", "llp"}
CODES = ("USD", "EUR", "GBP", "CAD", "AUD", "CHF", "JPY")
SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}


def _after(line, label):
    """The text after the first match of `label` on `line`, or None if it doesn't match."""
    m = label.search(line)
    return line[m.end():] if m else None


def _looks_like_id(token):
    has_digit = any(c.isdigit() for c in token)
    has_letter = any(c.isalpha() for c in token)
    return (has_digit and (has_letter or len(token) >= 5) and len(token) >= 3 and not token.upper().startswith("PO")
            and not DATE.fullmatch(token) and not PHONE.match(token))


def _invoice_number(lines):
    for label in NUMBER_LABELS:
        for i, line in enumerate(lines):
            rest = _after(line, label)
            if rest is None:
                continue
            for candidate in (rest, lines[i + 1] if i + 1 < len(lines) else ""):
                for token in INVOICE_ID.findall(candidate):
                    if _looks_like_id(token):
                        return token
                if candidate.strip():
                    break  # the label had a value on this line that isn't an id; don't look further down
    for line in lines:
        m = ID_SHAPED.search(line)
        if m:
            return m.group(1)
    return None


def _date(lines):
    for i, line in enumerate(lines):
        m = ISSUE_LABEL.search(line)
        if m is None or OTHER_DATE.search(line[:m.end()]):
            continue  # no label, or "Due date", "Dispatch date"
        rest = line[m.end():]
        before_due = OTHER_DATE.split(rest)[0]  # "issued on X and is due on Y" -> X
        previous = lines[i - 1] if i > 0 else ""
        nxt = lines[i + 1] if i + 1 < len(lines) and not rest.strip() else ""
        # A date OCR split over two lines ("January 06," / "Invoice date 2026") is tried joined.
        for candidate in (before_due, f"{previous} {before_due.strip()}", nxt):
            found = DATE.search(candidate)
            if found:
                return found.group(1)
    for line in lines:
        if not OTHER_DATE.search(line):
            m = DATE.search(line)
            if m:
                return m.group(1)
    return None


def _amounts(text):
    """Amounts with cents in `text`, as printed-style strings ("-1,141.62")."""
    return [("-" if (m.group(1) or m.group(2)) else "") + f"{m.group(3)}.{m.group(4)}" for m in AMOUNT.finditer(text)]


def _value(amount):
    return float(amount.replace(",", ""))


def _total(lines):
    for label in TOTAL_LABELS:
        for i, line in enumerate(lines):
            if NOT_TOTAL.search(line):
                continue
            rest = _after(line, label)
            if rest is None:
                continue
            for candidate in (rest, lines[i + 1] if i + 1 < len(lines) and not rest.strip() else ""):
                amounts = _amounts(candidate)
                if amounts:
                    return amounts[0] if label is TOTAL_LABELS[0] else amounts[-1]
    everything = [a for line in lines for a in _amounts(line)]
    return max(everything, key=lambda a: abs(_value(a))) if everything else None


def _is_monogram(word, rest):
    return word.isupper() and word.isalpha() and len(word) <= 3 and len(rest) >= 2


def _vendor(lines):
    for i, line in enumerate(lines[:12]):
        if RECIPIENT.search(line) or i > 0 and RECIPIENT.search(lines[i - 1]):
            continue  # "Bill to" and the name after it are the customer's
        words = line.split()
        if words and _is_monogram(words[0], words[1:]):
            words = words[1:]
        too_short = len(words) == 1 and len(words[0]) <= 3
        if not words or not words[0][:1].isupper() or NOT_A_NAME.search(" ".join(words)) or too_short:
            continue
        name = " ".join(words)
        if i + 1 < len(lines) and lines[i + 1].strip().lower() in SUFFIXES:
            name += " " + lines[i + 1].strip()
        return name
    return None


def _currency(text):
    for code in CODES:
        if re.search(rf"\b{code}\b", text):
            return code
    for symbol, code in SYMBOLS.items():
        if symbol in text:
            return code
    return None


def extract(text):
    """Invoice fields from OCR text by rules: vendor, invoice_number, date, total, currency (None if not found)."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return {"vendor": _vendor(lines), "invoice_number": _invoice_number(lines), "date": _date(lines),
            "total": _total(lines), "currency": _currency(text)}


def main():
    src, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(line) for line in open(src, encoding="utf-8") if line.strip()]
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            text = next(m["content"] for m in row["messages"] if m["role"] == "user")
            f.write(json.dumps({"id": row["id"], "output": json.dumps(extract(text))}) + "\n")
    print(json.dumps({"documents": len(rows), "out": out}))


if __name__ == "__main__":
    main()
