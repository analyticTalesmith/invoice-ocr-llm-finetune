"""Private details come out of the real-invoice text; the fields being scored stay in."""
import sys
import pytest

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from real_pilot_build import redact


def test_bank_details_are_removed():
    text = redact("EFT Remittance: Example Bank: 123456789 Account 987654321\nABA 111000025 Acct # 5551234", [])
    assert not any(n in text for n in ("123456789", "987654321", "111000025", "5551234"))


def test_emails_and_phones_are_removed():
    text = redact("jo@example.com (813) 555-0142 813-555-0143 8135550144 +18135550145 (813)555-0146 (321): 555-0147", [])
    assert "@" not in text and "555" not in text


def test_names_after_a_person_label_are_removed():
    text = redact("Attention: Jo Smith\nAccount Executive Pat Jones Deal #\nATTN: LEE GRAY", [])
    assert not any(n in text for n in ("Smith", "Jones", "GRAY"))


def test_listed_names_are_removed_whatever_their_case():
    assert "smith" not in redact("Paid by JO SMITH", ["Jo Smith"]).lower()


def test_role_after_attention_is_kept():
    assert "Accounts Payable" in redact("Attention: Accounts Payable", [])


def test_invoice_fields_are_kept():
    line = "Invoice # 0123-004567890 Date 09/30/2025 Total $1,234.50 Invoice 501234567 N100200300"
    assert redact(line, []) == line


def test_an_account_number_beside_a_bank_line_is_removed():
    text = redact("Routing #: 012345678\nAccount #: 87654321\nInvoice # 5521", [])
    assert "87654321" not in text and "5521" in text


def test_a_customer_account_number_away_from_bank_details_stays():
    assert "221009530" in redact("Account #: 221009530\nDue Date: April 10, 2026", [])


@pytest.mark.parametrize("text", ["Security Code: 2911", "PIN: Billing Period:\n2911\nApr 16"])
def test_account_pins_are_removed(text):
    assert "2911" not in redact(text, [])


def test_listed_text_can_carry_its_own_tag():
    assert redact("Acme 555 0001\nPat Jones", ["555 0001\t[bank number]", "Pat Jones"]) == "Acme [bank number]\n[name]"
