"""Training rows follow the label rules agreed on 2026-12-29, with the prompt used for every test."""
import json
import random

from gen2_dataset import cap_blank_vendors, fits, training_row

LABELS = {"vendor": "Oak Pool Service", "vendor_also": [], "invoice_number": "A-17", "date": "03/04/2025",
          "gross_total": "$250.00", "amount_due": "$250.00", "currency": "USD", "kind": "trade", "scan": "clean"}
TEXT = "Oak Pool Service\nInvoice # A-17\nDate 03/04/2025\nTotal $250.00"


def answer(row):
    return json.loads(row["messages"][2]["content"])


def test_a_row_is_the_frozen_prompt_the_text_and_the_answers_in_prompt_order():
    from real_pilot_both import PROMPT
    row = training_row("syn-1", LABELS, TEXT)
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == PROMPT and row["messages"][1]["content"] == TEXT
    assert list(answer(row)) == ["vendor", "invoice_number", "date", "gross_total", "amount_due", "currency"]
    assert answer(row)["gross_total"] == "$250.00"


def test_an_answer_ocr_lost_is_null_in_training():
    assert answer(training_row("syn-1", LABELS, TEXT.replace("A-17", "A-I7")))["invoice_number"] is None


def test_blank_vendors_are_capped_at_two_percent():
    rows = [training_row(f"syn-{k}", LABELS, TEXT if k >= 10 else TEXT.replace("Oak", "0ak")) for k in range(200)]
    kept = cap_blank_vendors(rows, random.Random(1))
    blank = sum(answer(r)["vendor"] is None for r in kept)
    assert len(kept) == 190 + blank and 0 < blank <= 0.02 * len(kept)


def test_rows_too_long_to_train_on_whole_are_left_out():
    row = training_row("syn-1", LABELS, TEXT)
    assert fits(row, lambda messages: 4096) and not fits(row, lambda messages: 4097)
