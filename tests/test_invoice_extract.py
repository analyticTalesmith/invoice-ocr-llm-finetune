"""Behaviour of the shared extraction helpers. All values here are invented."""

import json

from invoice_extract import (
    FIELDS,
    Word,
    normalize_amount,
    normalize_date,
    normalize_text,
    parse_prediction,
    score_document,
    serialize_pages,
)


# --- serializer ---------------------------------------------------------------

def test_words_on_one_line_are_joined_left_to_right_whatever_the_input_order():
    page = [Word("Total", 0.10, 0.50, 0.20, 0.52), Word("12.00", 0.70, 0.50, 0.80, 0.52),
            Word("due:", 0.22, 0.501, 0.30, 0.521)]
    assert serialize_pages([page]) == "Total due: 12.00"


def test_lines_are_ordered_top_to_bottom():
    page = [Word("second", 0.1, 0.30, 0.2, 0.32), Word("first", 0.1, 0.10, 0.2, 0.12)]
    assert serialize_pages([page]) == "first\nsecond"


def test_pages_are_marked_when_there_is_more_than_one():
    text = serialize_pages([[Word("a", 0.1, 0.1, 0.2, 0.12)], [Word("b", 0.1, 0.1, 0.2, 0.12)]])
    assert text == "--- page 1 ---\na\n--- page 2 ---\nb"


def test_empty_page_gives_empty_text():
    assert serialize_pages([[]]) == ""


# --- column-aware layout (run 2) --------------------------------------------------

def _line(text, left, top, height=0.012, char=0.008):
    """One printed line as word boxes, words separated by one character of space."""
    words, x = [], left
    for token in text.split():
        words.append(Word(token, x, top, x + char * len(token), top + height))
        x += char * (len(token) + 1)
    return words


def _sidebar_page():
    # A narrow vendor column on the left and the main column on the right, with different
    # line spacing, so only some rows happen to line up across the gutter.
    left = ["Oakhaven Facilities", "Maintenance", "670 Groundswell Road", "Chattanooga TN 37402",
            "(423) 555-0149", "Tax ID 00-7366759"]
    right = ["Larkspur & Pine Studio", "1207 Juniper Street", "Fort Collins CO 80524",
             "Particulars Qty Price", "Light fixture 1 108.92", "Door closer 1 62.47",
             "Plumbing labor 10 906.00", "HVAC filter 1 176.99"]
    page = []
    for i, text in enumerate(left):
        page += _line(text, 0.05, 0.10 + 0.031 * i)
    for i, text in enumerate(right):
        page += _line(text, 0.40, 0.10 + 0.022 * i)
    return page, left, right


def test_column_layout_keeps_a_sidebar_column_together():
    page, left, right = _sidebar_page()
    assert serialize_pages([page], layout="columns") == "\n".join(left + right)


def test_row_layout_is_unchanged_by_default():
    page, left, _ = _sidebar_page()
    assert serialize_pages([page]).splitlines()[0] == "Oakhaven Facilities Larkspur & Pine Studio"


def test_column_layout_keeps_labels_and_values_on_aligned_rows_together():
    rows = [("Subtotal", "1,925.83"), ("Sales tax", "139.62"), ("Shipping", "0.00"),
            ("Discount", "0.00"), ("Total (USD)", "2,065.45")]
    page = []
    for i, (label, value) in enumerate(rows):
        page += _line(label, 0.10, 0.50 + 0.03 * i) + _line(value, 0.75, 0.50 + 0.03 * i)
    assert serialize_pages([page], layout="columns") == "\n".join(f"{l} {v}" for l, v in rows)


def test_column_layout_reads_a_full_width_header_before_the_columns():
    page, left, right = _sidebar_page()
    page += _line("INVOICE", 0.40, 0.03)
    assert serialize_pages([page], layout="columns") == "\n".join(["INVOICE"] + left + right)


def test_column_layout_of_a_single_column_matches_row_layout():
    page = _line("first line", 0.1, 0.10) + _line("second line", 0.1, 0.13) + _line("third", 0.1, 0.16)
    assert serialize_pages([page], layout="columns") == serialize_pages([page])


# --- normalisation ------------------------------------------------------------

def test_amounts_become_integer_cents_across_formats():
    assert normalize_amount("$1,234.56") == 123456
    assert normalize_amount("1.234,56 EUR") == 123456
    assert normalize_amount("USD 12.5") == 1250
    assert normalize_amount("1234") == 123400
    assert normalize_amount("(50.00)") == -5000
    assert normalize_amount("1,250") == 125000
    assert normalize_amount("12,50") == 1250


def test_unparseable_amount_is_none():
    assert normalize_amount("see attached") is None
    assert normalize_amount(None) is None


def test_dates_become_iso_across_formats():
    for printed in ["03/14/2026", "March 14, 2026", "2026-03-14", "14-Mar-26", "Mar. 14 2026"]:
        assert normalize_date(printed) == "2026-03-14", printed


def test_impossible_dates_compare_by_their_printed_parts():
    # Some invoices print dates that don't exist; a copy in any format should still match.
    for printed in ["September 31, 2026", "Sept. 31 2026", "31 Sep 2026", "09/31/2026", "2026-09-31"]:
        assert normalize_date(printed) == "2026-09-31", printed
    assert normalize_date("02/29/2026") == "2026-02-29"
    assert normalize_date("31 Apr 2026") == "2026-04-31"


def test_unparseable_date_is_none():
    assert normalize_date("upon receipt") is None


def test_text_ignores_case_spacing_and_edge_punctuation():
    assert normalize_text("  ACME   Corp. ") == normalize_text("acme corp")
    assert normalize_text("#INV-0042") == normalize_text("inv-0042")


# --- prediction parsing -------------------------------------------------------

def test_prediction_in_a_code_fence_is_parsed():
    raw = '```json\n{"vendor": "Acme", "invoice_number": null}\n```'
    assert parse_prediction(raw) == {"vendor": "Acme", "invoice_number": None}


def test_invalid_prediction_is_none():
    assert parse_prediction("I could not find the fields") is None
    assert parse_prediction('["not", "an", "object"]') is None


# --- scoring ------------------------------------------------------------------

GOLD = {
    "vendor": ["Acme Corp", "ACME CORPORATION"],
    "invoice_number": ["INV-0042"],
    "date": ["03/14/2026"],
    "total": ["$1,250.00"],
    "currency": ["USD"],
}


def test_any_annotated_variant_counts_as_correct():
    pred = {"vendor": "Acme Corporation", "invoice_number": "INV-0042", "date": "03/14/2026",
            "total": "$1,250.00", "currency": "USD"}
    result = score_document(pred, GOLD)
    assert result["fields"]["vendor"] is True
    assert result["exact"] is True


def test_format_differences_in_dates_and_amounts_are_not_errors():
    pred = dict.fromkeys(FIELDS)
    pred.update(vendor="Acme Corp", invoice_number="inv-0042", date="2026-03-14",
                total="1250", currency="usd")
    assert score_document(pred, GOLD)["exact"] is True


def test_null_is_right_only_when_the_field_is_absent():
    gold = dict(GOLD, invoice_number=[])
    pred = {"vendor": "Acme Corp", "invoice_number": None, "date": "03/14/2026",
            "total": "1250.00", "currency": "USD"}
    assert score_document(pred, gold)["fields"]["invoice_number"] is True
    assert score_document(pred, GOLD)["fields"]["invoice_number"] is False


def test_value_for_an_absent_field_is_wrong():
    gold = dict(GOLD, currency=[])
    pred = {"vendor": "Acme Corp", "invoice_number": "INV-0042", "date": "03/14/2026",
            "total": "1250.00", "currency": "USD"}
    assert score_document(pred, gold)["fields"]["currency"] is False


def test_wrong_amount_is_wrong():
    pred = {"vendor": "Acme Corp", "invoice_number": "INV-0042", "date": "03/14/2026",
            "total": "1,205.00", "currency": "USD"}
    result = score_document(pred, GOLD)
    assert result["fields"]["total"] is False
    assert result["exact"] is False


def test_unparseable_prediction_scores_every_field_wrong():
    result = score_document(None, GOLD)
    assert result["valid_json"] is False
    assert not any(result["fields"].values())


def test_missing_key_in_prediction_counts_as_null():
    gold = dict(GOLD, currency=[])
    pred = {"vendor": "Acme Corp", "invoice_number": "INV-0042", "date": "03/14/2026",
            "total": "1250.00"}
    assert score_document(pred, gold)["fields"]["currency"] is True


def test_each_field_outcome_is_classified():
    gold = dict(GOLD, currency=[])
    pred = {"vendor": "Acme Corp", "invoice_number": None, "date": "04/01/2026",
            "total": "1250.00", "currency": "USD"}
    outcomes = score_document(pred, gold)["outcomes"]
    assert outcomes == {"vendor": "correct", "invoice_number": "missed", "date": "wrong",
                        "total": "correct", "currency": "invented"}


def test_absent_field_left_null_is_correct_outcome():
    gold = dict(GOLD, currency=[])
    pred = dict(vendor="Acme Corp", invoice_number="INV-0042", date="03/14/2026", total="1250")
    assert score_document(pred, gold)["outcomes"]["currency"] == "correct"


def test_invalid_json_outcome():
    assert set(score_document(None, GOLD)["outcomes"].values()) == {"invalid"}


def test_round_trip_of_target_json():
    # The training target is plain JSON with every field key present.
    target = {k: None for k in FIELDS}
    assert parse_prediction(json.dumps(target)) == target
