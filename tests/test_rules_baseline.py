"""Rules-only extractor: labelled fields by pattern, the vendor by position. All invoices here are invented."""

from rules_baseline import extract

PLAIN = """Northwind Paper Co
18 Mill Lane
Springfield, IL 62701
INVOICE
Invoice No NP-00412
Invoice date 03/14/2026
Due date 04/13/2026
Bill to
Acme Studio
Subtotal $1,200.00
Tax $96.00
Total $1,296.00"""


def test_labelled_fields_from_a_plain_invoice():
    out = extract(PLAIN)
    assert out == {"vendor": "Northwind Paper Co", "invoice_number": "NP-00412", "date": "03/14/2026",
                   "total": "1,296.00", "currency": "USD"}


def test_value_on_the_line_after_its_label():
    text = "Brightside Labs\nINVOICE DATE\n2026-01-10\nDUE DATE\n2026-01-25\nInvoice number\nBL-7781\nAmount due\nUSD 310.50"
    out = extract(text)
    assert (out["date"], out["invoice_number"], out["total"]) == ("2026-01-10", "BL-7781", "310.50")


def test_due_and_sent_dates_are_not_the_issue_date():
    text = "Brightside Labs\nPay by 02/23/2026\nSent 01/07/2026\nDate of issue 01/09/2026\nTotal $5.00"
    assert extract(text)["date"] == "01/09/2026"


def test_issue_date_in_a_sentence():
    text = "Brightside Labs\nThis invoice was issued on March 27, 2026 and is due on April 11, 2026.\nTotal $5.00"
    assert extract(text)["date"] == "March 27, 2026"


def test_subtotal_is_not_the_total_and_amount_due_wins():
    text = "Brightside Labs\nSubtotal $583.28\nTotal $600.00\nAmount due $615.36"
    assert extract(text)["total"] == "615.36"


def test_po_reference_is_not_the_invoice_number():
    text = "Brightside Labs\nRef PO-84098\nRef. BL-05197\nTotal $5.00"
    assert extract(text)["invoice_number"] == "BL-05197"


def test_monogram_before_the_name_is_skipped():
    assert extract("CE\nCopperline Electronics Depot\n960 Signal Hill Drive\nTotal $5.00")["vendor"] == \
        "Copperline Electronics Depot"
    assert extract("LB Larchmere Bookkeeping\n41 Ledger Court\nTotal $5.00")["vendor"] == "Larchmere Bookkeeping"


def test_name_wrapped_before_a_business_suffix_is_joined():
    assert extract("Bluewren Courier\nCo.\n12 Elm Road\nTotal $5.00")["vendor"] == "Bluewren Courier Co."


def test_no_name_at_the_top_gives_null_vendor():
    assert extract("INVOICE\nInvoice No X-100\nTotal $5.00")["vendor"] is None


def test_currency_from_code_or_symbol_and_null_when_neither():
    assert extract("Brightside Labs\nTotal EUR 5.00")["currency"] == "EUR"
    assert extract("Brightside Labs\nTotal £5.00")["currency"] == "GBP"
    assert extract("Brightside Labs\nTotal 5.00")["currency"] is None


def test_missing_fields_are_null():
    assert extract("Brightside Labs\nThank you") == {"vendor": "Brightside Labs", "invoice_number": None,
                                                     "date": None, "total": None, "currency": None}


def test_bare_no_label_and_id_shaped_fallback():
    assert extract("Brightside Labs\n12 Elm Road No. BL08114\nTotal $5.00")["invoice_number"] == "BL08114"
    assert extract("Brightside Labs\nBill Date\nBL-07833\nTotal $5.00")["invoice_number"] == "BL-07833"


def test_amount_now_due_and_ocr_hyphen_decimal():
    assert extract("Brightside Labs\nTax $5.00\nAmount now due: $3,007.49, payable by 02/06/2026")["total"] == "3,007.49"
    assert extract("Brightside Labs\nTotal (USD) $2,444-53")["total"] == "2,444.53"


def test_largest_amount_when_no_total_label():
    assert extract("Brightside Labs\n$218.92\n$3,586.89\n$12.00")["total"] == "3,586.89"


def test_credit_note_keeps_its_minus_sign():
    assert extract("Brightside Labs\nCREDIT NOTE\nTotal -$1,141.62")["total"] == "-1,141.62"
    assert extract("Brightside Labs\nTotal $-724.50")["total"] == "-724.50"


def test_recipient_after_bill_to_is_not_the_vendor():
    text = "BILL TO\nAcme Studio\n1 Main St\nBrightside Labs\n12 Elm Road\nTotal $5.00"
    assert extract(text)["vendor"] == "Brightside Labs"


def test_lowercase_fragment_is_not_a_name():
    assert extract("shipped\nBrightside Labs\nTotal $5.00")["vendor"] == "Brightside Labs"


def test_recipient_label_line_is_not_a_name():
    assert extract("DELIVER TO\nAcme Studio\nBrightside Labs\nTotal $5.00")["vendor"] == "Brightside Labs"
    assert extract("SHIPPING' TO\nAcme Studio\nBrightside Labs\nTotal $5.00")["vendor"] == "Brightside Labs"


def test_dates_and_phone_numbers_are_not_invoice_numbers():
    assert extract("Brightside Labs\nInvoice\n01/23/2026\nTotal $5.00")["invoice_number"] is None
    assert extract("Brightside Labs\nRef. 555-0108\nTotal $5.00")["invoice_number"] is None


def test_date_split_across_lines():
    assert extract("Brightside Labs\nJanuary 06,\nInvoice date 2026\nTotal $5.00")["date"] == "January 06, 2026"


def test_dispatch_date_is_not_the_issue_date():
    text = "Brightside Labs\nNo.\nBL-100\n18 Jan 2026\nDispatch date 17 Jan 2026\nTotal $5.00"
    assert extract(text)["date"] == "18 Jan 2026"
