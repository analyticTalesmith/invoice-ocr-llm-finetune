"""An answer goes to a person when it is blank or the invoice text doesn't print it."""
import pytest

from review_check import fields_to_review, readable_labels

TEXT = "Fenwicke & Sons Pool Service\nInvoice # INV-20451   Date 3/9/2026\nSubtotal $1,200.00\nTotal $1,284.00\nDeposit -$284.00\nBalance Due $1,000.00"
GOOD = {"vendor": "Fenwicke & Sons Pool Service", "invoice_number": "INV-20451", "date": "3/9/2026", "gross_total": "$1,284.00", "amount_due": "$1,000.00", "currency": "USD"}


def test_answers_printed_in_the_text_need_no_review():
    assert fields_to_review(GOOD, TEXT) == []


@pytest.mark.parametrize("field", ["vendor", "invoice_number", "date", "gross_total", "amount_due"])
@pytest.mark.parametrize("blank", [None, ""])
def test_a_blank_answer_needs_review(field, blank):
    assert fields_to_review(GOOD | {field: blank}, TEXT) == [field]


@pytest.mark.parametrize("field, value", [("vendor", "Fenwick Pools"), ("invoice_number", "INV-20457"), ("invoice_number", "2045"), ("date", "2026-03-19"),
                                          ("gross_total", "$1,248.00"), ("amount_due", "284.0.0")])
def test_an_answer_the_text_does_not_print_needs_review(field, value):
    assert fields_to_review(GOOD | {field: value}, TEXT) == [field]


@pytest.mark.parametrize("field, value", [("vendor", "FENWICKE &SONS POOL SERVICE"), ("invoice_number", "inv 20451"), ("date", "2026-03-09"), ("gross_total", "1284.00"), ("amount_due", 1000)])
def test_spacing_case_and_format_do_not_matter(field, value):
    assert fields_to_review(GOOD | {field: value}, TEXT) == []


def test_an_unreadable_reply_needs_review_on_every_field():
    assert fields_to_review(None, TEXT) == ["vendor", "invoice_number", "date", "gross_total", "amount_due"]


def test_a_training_label_is_blank_when_the_text_does_not_show_it():
    garbled = TEXT.replace("INV-20451", "INV-2O4S1").replace("3/9/2026", "3/9/2O26")
    labels = readable_labels(GOOD | {"vendor_also": []}, garbled)
    assert labels == GOOD | {"invoice_number": None, "date": None}


def test_a_garbled_vendor_falls_back_to_another_fair_name_that_is_readable():
    text = "Fenw1cke Sons P00l\nRemit to Okonjo Holdings, LLC\n" + TEXT.split("\n", 1)[1]
    assert readable_labels(GOOD | {"vendor_also": ["FSP", "Okonjo Holdings, LLC"]}, text)["vendor"] == "Okonjo Holdings, LLC"
    assert readable_labels(GOOD | {"vendor_also": ["FSP"]}, text)["vendor"] is None


def test_a_name_cut_off_mid_word_is_not_a_training_answer():
    text = "Fenw1cke Sons\nRemit to Fenwicke & Sons Po\n" + TEXT.split("\n", 1)[1]
    assert readable_labels(GOOD | {"vendor_also": ["Fenwicke & Sons Po"]}, text)["vendor"] is None
    assert readable_labels(GOOD | {"vendor_also": ["Fenwicke & Sons"]}, text)["vendor"] == "Fenwicke & Sons"
