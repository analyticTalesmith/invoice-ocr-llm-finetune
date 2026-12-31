"""One invoice is right only when all five fields are; blanks and unprinted answers go to a person."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from final_test_score import judge

TEXT = "Acme LLC\nInvoice 77\nDate 5/1/2026\nTotal $100.00"
GOLD = {"vendor": ["Acme", "Acme LLC"], "invoice_number": ["77"], "date": ["5/1/2026"],
        "gross_total": ["100.00"], "amount_due": ["100.00"], "currency": ["USD"]}
RIGHT = {"vendor": "Acme LLC", "invoice_number": "77", "date": "5/1/2026", "gross_total": "$100.00", "amount_due": "$100.00"}


def test_a_fully_right_answer_passes():
    assert judge(RIGHT, GOLD, TEXT) == (set(), set())


def test_a_blank_is_wrong_and_sent_to_a_person():
    assert judge(RIGHT | {"vendor": None}, GOLD, TEXT) == ({"vendor"}, {"vendor"})


def test_a_number_the_page_does_not_have_is_wrong_when_the_label_is_blank():
    gold = GOLD | {"invoice_number": []}
    assert judge(RIGHT, gold, TEXT) == ({"invoice_number"}, set())
    assert judge(RIGHT | {"invoice_number": None}, gold, TEXT) == (set(), {"invoice_number"})


def test_an_unreadable_answer_is_wrong_everywhere():
    assert judge(None, GOLD, TEXT)[0] == set(GOLD) - {"currency"}
