"""A date the invoice text doesn't show is flagged for review; any printed form of it passes."""
import pytest
from date_check import date_needs_review


@pytest.mark.parametrize("text", [
    "Invoice Date 06/01/2026", "DATE 6/1/2026 TERMS", "Date: 6/1/26", "June 1, 2026", "Jun 1 2026",
    "1 Jun 2026", "2026-06-01", "Invoice # 12 Date 1-Jun-26", "06.01.2026", "June 1st, 2026",
])
def test_printed_date_passes_in_any_format(text):
    assert not date_needs_review("2026-06-01", text)


def test_date_split_over_two_lines_passes():
    assert not date_needs_review("2026-06-01", "Invoice date June 1,\n2026")


@pytest.mark.parametrize("text", ["DATE: 51 20 / 26", "7 vy Mion dh Junc 26", "", "Due 6/20/2026"])
def test_date_the_text_does_not_show_is_flagged(text):
    assert date_needs_review("2026-06-01", text)


def test_digits_of_another_number_do_not_count():
    assert date_needs_review("2026-06-01", "Account 116/1/2026544")


def test_garbled_copy_is_flagged():
    assert date_needs_review("51 20 / 26", "DATE: 51 20 / 26")


def test_blank_date_is_flagged():
    assert date_needs_review(None, "Invoice Date 06/01/2026")
