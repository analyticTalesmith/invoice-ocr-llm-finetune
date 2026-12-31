"""Flag an extracted date for a person to review when the invoice text doesn't show it."""
import re

from invoice_extract import normalize_date

MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
PRINTED_DATE = re.compile(
    rf"(?<![\w/.-])(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}([/.-])\d{{1,2}}\1(?:\d{{4}}|\d{{2}})"
    rf"|\d{{1,2}}[ -]{MONTH},?[ -](?:\d{{4}}|\d{{2}})|{MONTH}\s+{DAY},?\s+\d{{4}})(?![\w/]|[.-]\d)", re.IGNORECASE)


def date_needs_review(date, text):
    """True unless `date` is a real date that `text` prints, in any common format.

    A pass means only that the date is on the page: it could still be the due date.
    """
    value = _iso(date)
    return value is None or value not in {_iso(m[0]) for m in PRINTED_DATE.finditer(text)}


def _iso(date):
    if not date or not PRINTED_DATE.fullmatch(date.strip()):
        return None
    tidy = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", date.strip(), flags=re.IGNORECASE)
    return normalize_date(re.sub(r"^(\d{1,2})\.(\d{1,2})\.", r"\1/\2/", tidy))
