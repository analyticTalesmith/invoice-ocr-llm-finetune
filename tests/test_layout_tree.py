"""Behaviour of the layout-tree reader: nested columns and rows, found from whitespace,
ruled lines and colour changes. All word boxes and images here are invented."""

import numpy as np
import pytest

from invoice_extract import Separator, Word, find_separators, serialize_pages
from test_invoice_extract import _line, _sidebar_page


def _block(lines, left, top, step=0.022):
    page = []
    for i, text in enumerate(lines):
        page += _line(text, left, top + step * i)
    return page


def _tree(page, separators=None):
    return serialize_pages([page], layout="tree",
                           separators=None if separators is None else [separators]).splitlines()


def _read_as_blocks(lines, *blocks):
    """Each block's lines appear whole, consecutively and in block order."""
    flat = [line for block in blocks for line in block]
    assert lines == flat


VENDOR = ["Acme Widgets Ltd", "1 Mill Lane", "Leeds LS1"]
BILL = ["Bill to", "Pine Studio", "9 Oak Road"]
SHIP = ["Ship to", "Pine Studio Depot", "4 Elm Way"]
NOTES = ["Notes", "Pay within thirty days", "Thank you"]
TOTALS = ["Subtotal 2,482.83", "Tax 0.00", "Total due USD 2,482.83"]
HEADER = "INVOICE INV-1042 issued 2026-03-01"


def _nested_page(gap, offset):
    """A full-width header, then three blocks side by side, then a one-wide and a two-wide block."""
    page = _line(HEADER, 0.05, 0.05)
    top = 0.05 + 0.012 + gap
    for i, block in enumerate((VENDOR, BILL, SHIP)):
        page += _block(block, 0.05 + 0.31 * i, top + offset * i)
    top += 3 * 0.022 + gap
    page += _block(NOTES, 0.05, top) + _block(TOTALS, 0.40, top + offset)
    return page


# --- the three layouts that defeat the column reader --------------------------------

@pytest.mark.parametrize("gap, offset", [
    (0.03, 0.004),    # whitespace between bands, blocks at slightly different heights
    (0.004, 0.004),   # no whitespace between bands
    (0.03, 0.0),      # blocks set in the same type, sharing baselines
    (0.004, 0.0),     # both at once
])
def test_spanning_header_then_three_blocks_then_two_blocks_read_block_by_block(gap, offset):
    _read_as_blocks(_tree(_nested_page(gap, offset)), [HEADER], VENDOR, BILL, SHIP, NOTES, TOTALS)


def test_columns_inside_a_column_are_read_left_then_right_within_it():
    # Left column: a heading over two small blocks side by side. Right column: one block.
    left_head = ["Remit to"]
    left_a, left_b = ["Acme Ltd", "PO Box 4", "Leeds"], ["Contact", "Jo Smith", "jo@acme.test"]
    right = ["Bill to", "Pine Studio", "9 Oak Road", "Fort Collins", "CO 80524"]
    page = _block(left_head, 0.05, 0.10) + _block(left_a, 0.05, 0.132) + _block(left_b, 0.25, 0.132)
    page += _block(right, 0.62, 0.10)
    _read_as_blocks(_tree(page), left_head, left_a, left_b, right)


# --- what must still read straight across -------------------------------------------

def test_labels_and_amounts_on_aligned_rows_stay_on_one_line():
    rows = [("Subtotal", "1,925.83"), ("Sales tax", "139.62"), ("Shipping", "0.00"),
            ("Discount", "0.00"), ("Total (USD)", "2,065.45")]
    page = []
    for i, (label, value) in enumerate(rows):
        page += _line(label, 0.10, 0.50 + 0.03 * i) + _line(value, 0.75, 0.50 + 0.03 * i)
    assert _tree(page) == [f"{label} {value}" for label, value in rows]


def test_labels_with_colons_and_text_values_stay_on_one_line():
    rows = [("Invoice:", "INV-1042"), ("Terms:", "Net thirty"), ("Customer:", "Pine Studio")]
    page = []
    for i, (label, value) in enumerate(rows):
        page += _line(label, 0.55, 0.10 + 0.022 * i) + _line(value, 0.75, 0.10 + 0.022 * i)
    assert _tree(page) == [f"{label} {value}" for label, value in rows]


def test_line_item_table_rows_stay_on_one_line():
    rows = [("Description", "Qty", "Price", "Amount"), ("Light fixture", "1", "108.92", "108.92"),
            ("Door closer", "2", "62.47", "124.94"), ("Plumbing labor", "10", "90.60", "906.00")]
    page = []
    for i, cells in enumerate(rows):
        for cell, left in zip(cells, (0.05, 0.50, 0.65, 0.80)):
            page += _line(cell, left, 0.40 + 0.022 * i)
    assert _tree(page) == [" ".join(cells) for cells in rows]


def test_the_column_readers_cases_still_hold():
    page, left, right = _sidebar_page()
    assert _tree(page) == left + right
    page += _line("INVOICE", 0.40, 0.03)
    assert _tree(page) == ["INVOICE"] + left + right
    single = _line("first line", 0.1, 0.10) + _line("second line", 0.1, 0.13) + _line("third", 0.1, 0.16)
    assert _tree(single) == ["first line", "second line", "third"]


# --- ruled lines and colour changes ---------------------------------------------------

def test_a_ruled_line_separates_bands_that_have_no_whitespace_between_them():
    # Two side-by-side blocks directly under a two-line full-width paragraph; only a rule divides them.
    para = ["Thank you for your business with us this quarter", "All amounts are in US dollars"]
    page = _block(para, 0.05, 0.10) + _block(VENDOR, 0.05, 0.144) + _block(BILL, 0.05 + 0.31, 0.144)
    rule = Separator("h", 0.1405, 0.02, 0.98)
    _read_as_blocks(_tree(page, [rule]), para, VENDOR, BILL)


def test_a_vertical_rule_splits_blocks_whose_gutter_is_too_narrow_for_whitespace_alone():
    left, right = ["Acme Widgets Ltd", "1 Mill Lane", "Leeds LS1"], ["Pine Studio", "9 Oak Road", "Fort Collins"]
    page = _block(left, 0.05, 0.10) + _block(right, 0.05 + 0.008 * 17.5, 0.10)  # ~1.5 characters apart
    rule = Separator("v", 0.05 + 0.008 * 16.75, 0.09, 0.16)
    _read_as_blocks(_tree(page, [rule]), left, right)


def test_rules_that_words_cross_are_ignored():
    page = _block(VENDOR, 0.05, 0.10)
    crossing = Separator("h", 0.10 + 0.006, 0.0, 1.0)  # through the middle of the first line
    assert _tree(page, [crossing]) == VENDOR


def _image(height=800, width=600):
    return np.full((height, width, 3), 255, dtype=np.uint8)


def test_a_drawn_rule_is_found_as_a_horizontal_separator():
    image = _image()
    image[400:403, 60:540] = 0
    found = [s for s in find_separators(image) if s.axis == "h"]
    assert len(found) == 1
    assert found[0].pos == pytest.approx(401.5 / 800, abs=0.005)
    assert found[0].start == pytest.approx(0.1, abs=0.01) and found[0].end == pytest.approx(0.9, abs=0.01)


def test_the_edges_of_a_shaded_box_are_found_on_both_axes():
    image = _image()
    image[200:600, 300:570] = (230, 236, 245)  # a pale blue panel
    found = find_separators(image)
    horizontal = sorted(s.pos for s in found if s.axis == "h")
    vertical = sorted(s.pos for s in found if s.axis == "v")
    assert horizontal == pytest.approx([0.25, 0.75], abs=0.005)
    assert vertical == pytest.approx([0.5, 0.95], abs=0.005)


def test_a_very_pale_panel_and_a_short_filled_box_are_found():
    image = _image()
    image[500:600, 40:300] = (248, 249, 250)   # a barely tinted notes panel
    image[520:560, 330:570] = (190, 70, 20)    # a one-line "balance due" bar
    found = find_separators(image)
    assert sum(s.axis == "h" for s in found) == 4
    assert sum(s.axis == "v" for s in found) == 4


def test_text_and_scan_speckle_are_not_separators():
    rng = np.random.default_rng(0)
    image = _image()
    for row in range(40, 760, 30):            # lines of "text": letter strokes 18 px tall
        for col in range(40, 560, 14):
            image[row:row + 18, col:col + 6] = 30
    speckle = rng.random(image.shape[:2]) < 0.02
    image[speckle] = 0
    assert find_separators(image) == []


def test_boxed_fields_side_by_side_read_box_by_box_when_their_edges_are_drawn():
    boxes = [["INVOICE DATE", "02/02/2026"], ["DUE DATE", "03/04/2026"], ["TERMS", "Due on receipt"]]
    page, rules = [], []
    for i, box in enumerate(boxes):
        left = 0.06 + 0.30 * i
        page += _block(box, left + 0.015, 0.20)
        rules += [Separator("v", left, 0.19, 0.25), Separator("v", left + 0.28, 0.19, 0.25)]
    _read_as_blocks(_tree(page, rules), *boxes)


def test_a_two_line_header_block_beside_a_two_line_title_block_reads_block_by_block():
    vendor = ["Ninefold IT Support", "88 Relay Street, Raleigh NC 27601"]
    title = ["STATEMENT / INVOICE", "Reference NF-01099"]
    page = _block(vendor, 0.05, 0.04) + _block(title, 0.76, 0.04)
    _read_as_blocks(_tree(page), vendor, title)


def test_two_aligned_rows_across_a_narrow_gutter_stay_together():
    rows = [("Larkspur & Pine Studio", "Ship to the workshop"), ("1207 Juniper Street", "45 Old Mill Road")]
    page = []
    for i, (a, b) in enumerate(rows):
        page += _line(a, 0.05, 0.30 + 0.022 * i) + _line(b, 0.05 + 0.008 * 26, 0.30 + 0.022 * i)
    assert _tree(page) == [f"{a} {b}" for a, b in rows]
