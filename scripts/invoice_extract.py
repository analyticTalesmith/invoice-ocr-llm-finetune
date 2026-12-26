"""Shared pieces for 06: OCR serializer, target fields, normalisation and scoring.

Labelling rules (decided 2026-12-14):
1. Missing fields are null.
2. Fields that occur several times: any annotated instance counts as correct.
3. Values are extracted as printed; code normalises dates and amounts before scoring.
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from statistics import median

from dateutil import parser as dateparser

FIELDS = ["vendor", "invoice_number", "date", "total", "currency"]

SYSTEM_PROMPT = (
    "Extract invoice fields from the OCR text. Reply with JSON only, with exactly these keys: "
    "vendor, invoice_number, date, total, currency. Copy vendor, invoice_number, date and total "
    "exactly as printed. currency is the ISO 4217 code (for example USD). Use null for any field "
    "the document does not show."
)


# --- serializer ---------------------------------------------------------------

@dataclass(frozen=True)
class Word:
    text: str
    left: float
    top: float
    right: float
    bottom: float


def _rows(words, tolerance=None):
    """Group words into rows by vertical centre, then order each row left to right."""
    if not words:
        return []
    if tolerance is None:
        tolerance = median(w.bottom - w.top for w in words) / 2
    ordered = sorted(words, key=lambda w: (w.top + w.bottom) / 2)
    rows, current, centre = [], [], None
    for word in ordered:
        mid = (word.top + word.bottom) / 2
        if current and mid - centre > tolerance:
            rows.append(current)
            current = []
        current.append(word)
        centre = sum((w.top + w.bottom) / 2 for w in current) / len(current)
    rows.append(current)
    return [sorted(row, key=lambda w: w.left) for row in rows]


def _lines(words, tolerance=None):
    return [" ".join(w.text for w in row) for row in _rows(words, tolerance)]


# Column-aware layout (run 2). A page is split, recursively, into bands at clear horizontal
# whitespace and then into columns at a vertical gutter, but only where the rows on the two
# sides of the gutter don't line up: rows that share baselines (label and value, table cells)
# stay together, while a sidebar with its own line spacing is read as a block of its own.
BAND_GAP_HEIGHTS = 1.5      # horizontal whitespace, in median word heights, that starts a new band
GUTTER_CHARS = 2.5          # vertical whitespace, in median character widths, that can split columns
MIN_COLUMN_ROWS = 3         # each side of a column split needs at least this many rows
WIDE_GUTTER_CHARS = 8       # (tree) across a gutter this wide, in characters, two rows a side will do
ALIGNED_HEIGHTS = 0.25      # rows whose centres are this close (in word heights) share a baseline
MAX_ALIGNED_SHARE = 0.8     # at or above this share of aligned rows, the sides are one table


def _centre(row):
    return sum((w.top + w.bottom) / 2 for w in row) / len(row)


def _bands(words, gap):
    bands, current, bottom = [], [], None
    for word in sorted(words, key=lambda w: w.top):
        if current and word.top - bottom >= gap:
            bands.append(current)
            current = []
        current.append(word)
        bottom = word.bottom if len(current) == 1 else max(bottom, word.bottom)
    bands.append(current)
    return bands


def _column_split(words, height, gutter):
    """(left, right) at the widest gutter whose sides don't share baselines, or None."""
    spans = []
    for word in sorted(words, key=lambda w: w.left):
        if spans and word.left - spans[-1][1] < gutter:
            spans[-1][1] = max(spans[-1][1], word.right)
        else:
            spans.append([word.left, word.right])
    gaps = sorted(((spans[i + 1][0] - spans[i][1], spans[i][1]) for i in range(len(spans) - 1)),
                  reverse=True)
    for _, edge in gaps:
        left = [w for w in words if w.right <= edge]
        right = [w for w in words if w.right > edge]
        left_rows, right_rows = _rows(left, height / 2), _rows(right, height / 2)
        if min(len(left_rows), len(right_rows)) < MIN_COLUMN_ROWS:
            continue
        fewer, more = sorted((left_rows, right_rows), key=len)
        other = [_centre(r) for r in more]
        aligned = sum(any(abs(_centre(r) - c) <= ALIGNED_HEIGHTS * height for c in other) for r in fewer)
        if aligned / len(fewer) < MAX_ALIGNED_SHARE:
            return left, right
    return None


def _column_lines(words, height, gutter):
    bands = _bands(words, BAND_GAP_HEIGHTS * height)
    if len(bands) > 1:
        return [line for band in bands for line in _column_lines(band, height, gutter)]
    split = _column_split(words, height, gutter)
    if split:
        return [line for side in split for line in _column_lines(side, height, gutter)]
    return _lines(words, height / 2)


# Layout tree (run 5). The page is read as a tree of regions: each region is cut into
# horizontal bands, or into side-by-side columns, and each piece is read the same way, so
# columns can hold rows that hold columns again. Bands are cut at clear whitespace, at ruled
# lines or colour edges that span the region, and wherever the column structure changes (a
# gutter that runs down some rows but is crossed by the rows above or below it). Columns are
# cut at a gutter of whitespace, or at a vertical rule or colour edge, unless the two sides
# are one table: rows that line up and whose right side is mostly figures, or whose left side
# is mostly labels.

@dataclass(frozen=True)
class Separator:
    """A ruled line or colour edge, in page-relative coordinates.

    axis "h" is a horizontal line at y=pos running from x=start to x=end; "v" is a vertical
    line at x=pos running from y=start to y=end.
    """
    axis: str
    pos: float
    start: float
    end: float


SEPARATOR_SPAN = 0.8        # a horizontal separator must cover this share of the region's width
NUMERIC_ROW_SHARE = 0.5     # a right side whose rows are more often figures than this is a table column
LABEL_ROW_SHARE = 0.6       # a left side whose rows are at least this often labels is a label column
LABEL_WORDS = {"invoice", "inv", "date", "due", "no", "number", "total", "subtotal", "tax", "vat",
               "amount", "balance", "terms", "po", "order", "reference", "ref", "customer", "account",
               "payment", "issued", "currency", "discount", "shipping", "qty", "quantity", "price"}


def _is_figure(text):
    """True when at least half of the letters and digits are digits (amounts, dates, codes)."""
    chars = [c for c in text if c.isalnum()]
    return bool(chars) and sum(c.isdigit() for c in chars) / len(chars) >= 0.5


def _is_label(text):
    first = re.sub(r"[^a-z]", "", text.split()[0].lower()) if text.split() else ""
    return text.rstrip().endswith(":") or first in LABEL_WORDS


def _is_table(left, right, height):
    """True when the two sides of a gutter read as one table rather than two blocks."""
    left_rows, right_rows = _rows(left, height / 2), _rows(right, height / 2)
    fewer, more = sorted((left_rows, right_rows), key=len)
    other = [_centre(r) for r in more]
    aligned = sum(any(abs(_centre(r) - c) <= ALIGNED_HEIGHTS * height for c in other) for r in fewer)
    if aligned / len(fewer) < MAX_ALIGNED_SHARE:
        return False
    right_text = [" ".join(w.text for w in r) for r in right_rows]
    left_text = [" ".join(w.text for w in r) for r in left_rows]
    figures = sum(map(_is_figure, right_text)) / len(right_text)
    labels = sum(map(_is_label, left_text)) / len(left_text)
    return figures > NUMERIC_ROW_SHARE or labels >= LABEL_ROW_SHARE


def _free_spans(row):
    """The horizontal stretches of a row that no word covers, outermost ones unbounded."""
    spans = []
    for word in sorted(row, key=lambda w: w.left):
        if spans and word.left <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], word.right)
        else:
            spans.append([word.left, word.right])
    edges = [float("-inf")] + [x for span in spans for x in span] + [float("inf")]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def _narrow(interval, row, width):
    """The part of interval that stays free in row, if at least width wide, else None."""
    best = None
    for a, b in _free_spans(row):
        lo, hi = max(interval[0], a), min(interval[1], b)
        if hi - lo >= width and (best is None or hi - lo > best[1] - best[0]):
            best = (lo, hi)
    return best


def _supports(row, cut):
    """True when the row has words on both sides of the cut."""
    return (any((w.left + w.right) / 2 < cut for w in row)
            and any((w.left + w.right) / 2 >= cut for w in row))


def _clean(rows, k):
    """True when a horizontal line between rows k-1 and k touches no word."""
    return k in (0, len(rows)) or (max(w.bottom for row in rows[:k] for w in row)
                                   <= min(w.top for row in rows[k:] for w in row))


def _trimmed(rows, first, end, cut, width):
    """The run cut down to where both sides have words, widened to lines that touch no word.

    Rows at either end with words on one side only (a header that stops short of the gutter)
    are dropped; the ends then move out to the nearest boundary within the run that no word
    crosses, so lines set a little above or below their neighbours stay with them. None when
    fewer than one row has words on both sides.
    """
    sides = [r for r in range(first, end) if _supports(rows[r], cut)]
    left = [r for r in range(first, end) if any((w.left + w.right) / 2 < cut for w in rows[r])]
    right = [r for r in range(first, end) if any((w.left + w.right) / 2 >= cut for w in rows[r])]
    if not (sides or (left and right)):
        return None
    top, bottom = max(left[0], right[0]), min(left[-1], right[-1]) + 1
    if top >= bottom:
        return None
    while top > first and not _clean(rows, top):
        top -= 1
    while bottom < end and not _clean(rows, bottom):
        bottom += 1
    return top, bottom, cut, width


def _gutter_runs(rows, gutter):
    """Runs of consecutive rows sharing a free vertical gutter: (first, end, cut, width).

    Each gap of at least `gutter` seeds a run that grows up and down while the rows leave part
    of it free; the run is then trimmed to rows that have words on both sides, so a header
    that merely stops short of the gutter is not taken into the columns below it.
    """
    runs = set()
    for i, row in enumerate(rows):
        for seed in _free_spans(row)[1:-1]:
            if seed[1] - seed[0] < gutter:
                continue
            interval, first, end = seed, i, i + 1
            while first > 0 and (narrowed := _narrow(interval, rows[first - 1], gutter)):
                interval, first = narrowed, first - 1
            while end < len(rows) and (narrowed := _narrow(interval, rows[end], gutter)):
                interval, end = narrowed, end + 1
            run = _trimmed(rows, first, end, (interval[0] + interval[1]) / 2, interval[1] - interval[0])
            if run:
                runs.add(run)
    return runs


def _rule_runs(rows, separators, height):
    """Runs of consecutive rows divided by a vertical separator that no word in them crosses.

    A drawn divider outranks any whitespace gutter, so its width counts as unbounded.
    """
    runs = set()
    for sep in (s for s in separators if s.axis == "v"):
        first = None
        for i, row in enumerate(rows + [None]):
            inside = (row is not None and sep.start - height / 2 <= _centre(row) <= sep.end + height / 2
                      and not any(w.left < sep.pos < w.right for w in row))
            if inside and first is None:
                first = i
            elif not inside and first is not None:
                run = _trimmed(rows, first, i, sep.pos, float("inf"))
                if run:
                    runs.add(run)
                first = None
    return runs


def _column_runs(rows, separators, height, gutter):
    """Gutter and rule runs whose sides are two blocks, not one table.

    Each side of a whitespace gutter needs MIN_COLUMN_ROWS rows, or two across a gutter of at
    least WIDE_GUTTER_CHARS (a two-line header block beside a two-line title); a drawn divider
    is evidence enough on its own, so the sides of a rule (boxed fields one line tall) need one.
    """
    valid = []
    for first, end, cut, width in _gutter_runs(rows, gutter) | _rule_runs(rows, separators, height):
        words = [w for row in rows[first:end] for w in row]
        left = [w for w in words if (w.left + w.right) / 2 < cut]
        right = [w for w in words if (w.left + w.right) / 2 >= cut]
        if width == float("inf"):
            least = 1
        elif width >= WIDE_GUTTER_CHARS / GUTTER_CHARS * gutter:
            least = 2
        else:
            least = MIN_COLUMN_ROWS
        if min(len(_rows(left, height / 2)) if left else 0,
               len(_rows(right, height / 2)) if right else 0) < least:
            continue
        if _is_table(left, right, height):
            continue
        valid.append((first, end, cut, width))
    return valid


def _rule_band(words, separators):
    """(above, below) at the first horizontal separator that spans the region and crosses no word."""
    left, right = min(w.left for w in words), max(w.right for w in words)
    for sep in sorted((s for s in separators if s.axis == "h"), key=lambda s: s.pos):
        if min(sep.end, right) - max(sep.start, left) < SEPARATOR_SPAN * (right - left):
            continue
        if any(w.top < sep.pos < w.bottom for w in words):
            continue
        above = [w for w in words if (w.top + w.bottom) / 2 < sep.pos]
        below = [w for w in words if (w.top + w.bottom) / 2 >= sep.pos]
        if above and below:
            return above, below
    return None


def _tree_lines(words, separators, height, gutter):
    bands = _bands(words, BAND_GAP_HEIGHTS * height)
    if len(bands) == 1:
        bands = _rule_band(words, separators) or bands
    if len(bands) > 1:
        return [line for band in bands for line in _tree_lines(band, separators, height, gutter)]
    rows = _rows(words, height / 2)
    runs = _column_runs(rows, separators, height, gutter)
    if runs:
        # The widest gutter is the main division. Where it runs only part of the way, the region
        # is first cut into bands at its ends; narrower gutters are left to the pieces.
        first, end, cut, _ = max(runs, key=lambda r: r[3])
        if first > 0 or end < len(rows):
            groups = [g for g in (rows[:first], rows[first:end], rows[end:]) if g]
            return [line for group in groups
                    for line in _tree_lines([w for row in group for w in row], separators, height, gutter)]
        left = [w for w in words if (w.left + w.right) / 2 < cut]
        right = [w for w in words if (w.left + w.right) / 2 >= cut]
        return _tree_lines(left, separators, height, gutter) + _tree_lines(right, separators, height, gutter)
    return [" ".join(w.text for w in row) for row in rows]


def find_separators(image, min_width=0.1, min_height=0.03, edge=15, merge_px=4, max_gap_px=2, min_solid=0.9):
    """Ruled lines and colour edges in a page image (H x W x 3, uint8), as Separators.

    An edge is a step of more than `edge` (summed over the colour channels) between
    neighbouring pixels; a separator is a run of edge pixels at least `min_width` of the page
    width long (horizontal) or `min_height` of its height (vertical: boxes are often one line
    tall, and letters are shorter still), allowing gaps of `max_gap_px` as long as `min_solid` of the run is edge. Edges within `merge_px` of each other (the two sides
    of a ruled line) become one separator.
    """
    import numpy as np

    pixels = image.astype(np.int16)
    found = []
    for axis, steps, share in (("h", np.abs(np.diff(pixels, axis=0)).sum(axis=2) > edge, min_width),
                               ("v", np.abs(np.diff(pixels, axis=1)).sum(axis=2).T > edge, min_height)):
        length = steps.shape[1]
        segments = []
        for index in np.flatnonzero(steps.sum(axis=1) >= share * length):
            line = np.concatenate(([0], steps[index].astype(np.int8), [0]))
            changes = np.flatnonzero(np.diff(line))
            runs = []
            for start, stop in zip(changes[::2], changes[1::2]):
                if runs and start - runs[-1][1] <= max_gap_px:
                    runs[-1][1] = stop
                    runs[-1][2] += stop - start
                else:
                    runs.append([start, stop, stop - start])
            segments += [(index + 1, a, b) for a, b, solid in runs
                         if b - a >= share * length and solid >= min_solid * (b - a)]
        merged = []
        for pos, a, b in sorted(segments):
            last = merged[-1] if merged else None
            if last and pos - last[0][-1] <= merge_px and a < last[2] and b > last[1]:
                last[0].append(pos)
                last[1], last[2] = min(last[1], a), max(last[2], b)
            else:
                merged.append([[pos], a, b])
        across = image.shape[0] if axis == "h" else image.shape[1]
        found += [Separator(axis, sum(p) / len(p) / across, a / length, b / length) for p, a, b in merged]
    return found


def _page_lines(words, layout, separators=()):
    if layout == "rows" or not words:
        return _lines(words)
    height = median(w.bottom - w.top for w in words)
    char = median((w.right - w.left) / len(w.text) for w in words)
    if layout == "tree":
        return _tree_lines(words, list(separators), height, GUTTER_CHARS * char)
    return _column_lines(words, height, GUTTER_CHARS * char)


def serialize_pages(pages, layout="rows", separators=None):
    """Turn word boxes (one list per page) into prompt text.

    layout "rows" (run 1) reads each page row by row across its full width; "columns" (run 2)
    first separates columns whose rows don't line up, such as a sidebar; "tree" (run 5) reads
    nested bands and columns, using `separators` (one list of Separator per page, from
    find_separators) as well as whitespace when they are given.
    """
    separators = separators or [()] * len(pages)
    if len(pages) == 1:
        return "\n".join(_page_lines(pages[0], layout, separators[0]))
    parts = []
    for number, (words, seps) in enumerate(zip(pages, separators), start=1):
        parts.append(f"--- page {number} ---")
        parts.extend(_page_lines(words, layout, seps))
    return "\n".join(parts)


# --- normalisation ------------------------------------------------------------

def normalize_text(value):
    if value is None:
        return None
    collapsed = " ".join(str(value).casefold().split())
    return collapsed.strip(" .,:;#*-_'\"()[]") or None


def normalize_amount(value):
    """Printed amount -> integer cents, or None if it isn't a number."""
    if value is None:
        return None
    text = str(value).strip()
    negative = text.startswith("(") and text.endswith(")") or "-" in text
    digits = re.sub(r"[^\d.,]", "", text)
    if not re.search(r"\d", digits):
        return None
    if "," in digits and "." in digits:
        decimal = "," if digits.rfind(",") > digits.rfind(".") else "."
    elif "," in digits:
        decimal = None if re.fullmatch(r"\d{1,3}(,\d{3})+", digits) else ","
    elif "." in digits:
        decimal = None if re.fullmatch(r"\d{1,3}(\.\d{3}){2,}", digits) else "."
    else:
        decimal = None
    if decimal:
        whole, _, fraction = digits.rpartition(decimal)
        whole = re.sub(r"[.,]", "", whole)
    else:
        whole, fraction = re.sub(r"[.,]", "", digits), ""
    if len(fraction) > 2 or not (whole or fraction):
        return None
    cents = int(whole or "0") * 100 + int((fraction + "00")[:2])
    return -cents if negative else cents


def normalize_date(value):
    """Printed date -> ISO date string, or None if it doesn't parse."""
    if value is None:
        return None
    try:
        parsed = dateparser.parse(str(value), default=datetime(1900, 1, 1))
    except (ValueError, OverflowError):
        return _calendar_parts(str(value))
    return parsed.date().isoformat()


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _calendar_parts(text):
    """YYYY-MM-DD from a date that doesn't exist (e.g. September 31), or None.

    Reads ISO, month/day/year, "Month D, YYYY" and "D Month YYYY" without checking the calendar,
    so a copy of an impossible printed date still matches the same date in another format.
    """
    t = text.strip().lower()
    numeric = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t) or re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if numeric:
        a, b, c = numeric.groups()
        year, month, day = (a, b, c) if len(a) == 4 else (c, a, b)
    else:
        named = (re.fullmatch(r"([a-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", t)
                 or re.fullmatch(r"(\d{1,2})\s+([a-z]{3})[a-z]*\.?,?\s+(\d{4})", t))
        if not named:
            return None
        first, second, year = named.groups()
        month_name, day = (first, second) if first.isalpha() else (second, first)
        if month_name not in _MONTHS:
            return None
        month = _MONTHS[month_name]
    month, day = int(month), int(day)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{int(year):04d}-{month:02d}-{day:02d}"


NORMALIZERS = {
    "vendor": normalize_text,
    "invoice_number": normalize_text,
    "date": normalize_date,
    "total": normalize_amount,
    "currency": normalize_text,
}


# --- prediction parsing and scoring ---------------------------------------------

def parse_prediction(raw):
    """Model output -> dict, or None if it isn't a JSON object."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _field_correct(field, predicted, gold_values):
    if not gold_values:
        return predicted is None or normalize_text(predicted) is None
    if predicted is None:
        return False
    normalize = NORMALIZERS[field]
    # A value that won't normalise (e.g. an odd date) can still match exactly as text.
    pred_forms = {normalize(predicted), normalize_text(predicted)} - {None}
    gold_forms = set()
    for value in gold_values:
        gold_forms |= {normalize(value), normalize_text(value)} - {None}
    return bool(pred_forms & gold_forms)


def _outcome(field, predicted, gold_values):
    """correct | missed (null, but present) | invented (value, but absent) | wrong (other value)."""
    if _field_correct(field, predicted, gold_values):
        return "correct"
    if not gold_values:
        return "invented"
    if predicted is None or normalize_text(predicted) is None:
        return "missed"
    return "wrong"


def score_document(prediction, gold):
    """prediction: parsed dict or None. gold: field -> list of accepted printed values."""
    valid = prediction is not None
    if valid:
        outcomes = {f: _outcome(f, prediction.get(f), gold[f]) for f in FIELDS}
    else:
        outcomes = dict.fromkeys(FIELDS, "invalid")
    fields = {f: outcomes[f] == "correct" for f in FIELDS}
    return {"valid_json": valid, "fields": fields, "outcomes": outcomes,
            "exact": all(fields.values())}
