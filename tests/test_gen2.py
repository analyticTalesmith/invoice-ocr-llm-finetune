"""The part 2 generator: every invoice is its own, its labels are on the page, and its sums add up."""
import html
import json
import random
import re
from pathlib import Path

import pytest

from gen2_content import make_invoice
from gen2_page import page_html

BATCH = [make_invoice(random.Random(seed)) for seed in range(400)]


def squash(text):
    return re.sub(r"[\W_]+", "", text).lower()


def visible(invoice, seed=0):
    body = page_html(invoice, random.Random(seed))
    body = re.sub(r"(?s)<(style|title).*?</\1>", " ", body)
    return html.unescape(re.sub(r"<[^>]+>", " ", body))


def share(test):
    return sum(map(bool, map(test, BATCH))) / len(BATCH)


def test_same_seed_gives_the_same_page():
    pages = [page_html(make_invoice(random.Random(7)), random.Random(7)) for _ in range(2)]
    assert pages[0] == pages[1]


def test_vendors_and_customers_rarely_repeat():
    assert len({i["vendor"]["name"] for i in BATCH}) > 380
    assert len({i["customer"]["name"] for i in BATCH}) > 380


def test_the_customer_is_never_the_vendor():
    assert all(squash(i["customer"]["name"]) != squash(i["vendor"]["name"]) for i in BATCH)


@pytest.mark.parametrize("field", ["vendor", "invoice_number", "date", "gross_total", "amount_due"])
def test_every_label_is_printed_on_the_page(field):
    missing = [n for n, i in enumerate(BATCH)
               if i["labels"][field] and squash(i["labels"][field]) not in squash(visible(i, n))]
    assert missing == []


def test_the_money_adds_up():
    for i in BATCH:
        assert sum(line["amount"] for line in i["lines"]) == i["subtotal"]
        assert i["gross"] == i["subtotal"] + i["tax"]
        assert i["due"] == i["gross"] + sum(cents for _, cents in i["adjustments"])
        assert i["due"] > 0


def test_the_two_amounts_differ_about_as_often_as_on_real_invoices():
    assert 0.12 < share(lambda i: i["gross"] != i["due"]) < 0.35


def test_a_few_invoices_have_no_number():
    assert 0.01 < share(lambda i: i["labels"]["invoice_number"] is None) < 0.09


def test_wording_and_dates_vary():
    assert len({i["words"]["number"] for i in BATCH}) >= 15
    assert len({re.sub(r"[A-Za-z]{3,}", "Mon", re.sub(r"\d", "9", i["labels"]["date"])) for i in BATCH}) >= 9


def test_every_kind_of_invoice_appears():
    assert {i["kind"] for i in BATCH} == {"trade", "letter", "utility", "newspaper", "tv", "simple"}


def test_contact_details_are_unusable():
    for n, i in enumerate(BATCH[:150]):
        text = visible(i, n)
        assert all(p[4:7] == "555" for p in re.findall(r"\d{3}-\d{3}-\d{4}", text.replace(") ", "-").replace("(", "")))
        assert not re.search(r"\.(com|net|org|gov)\b", text)


def test_no_real_vendor_is_copied():
    real = [Path(f"data/{d}/labels.json") for d in ("real_pilot", "real_test")]
    if not all(p.exists() for p in real):
        pytest.skip("real labels stay on one machine")
    names = {squash(name) for p in real for label in json.loads(p.read_text(encoding="utf-8")).values()
             for name in label.get("vendor", [])}
    ours = {squash(i[side][key]) for i in BATCH for side, key in (("vendor", "name"), ("customer", "name"))}
    ours |= {squash(name) for i in BATCH for name in i["vendor"]["also"]}
    assert not names & ours


def test_line_items_are_not_repeated_word_for_word():
    for i in BATCH:
        if i["kind"] not in ("tv", "utility"):
            texts = [line["text"] for line in i["lines"]]
            assert len(set(texts)) >= 0.8 * len(texts), texts


def test_only_countable_things_have_quantities():
    assert not [line for i in BATCH for line in i["lines"] if line["qty"] > 1 and ("Postage" in line["text"] or "Audit" in line["text"])]


def test_the_vendor_sometimes_appears_only_at_the_bottom():
    def low(n, i):
        text = squash(visible(i, n))
        return text.index(squash(i["vendor"]["name"])) > text.index(squash(i["lines"][0]["text"]))
    assert 0.03 < sum(low(n, i) for n, i in enumerate(BATCH)) / len(BATCH) < 0.2


def test_many_vendors_go_by_more_than_one_name():
    assert 0.3 < share(lambda i: i["vendor"]["also"]) < 0.7


def test_other_vendor_names_are_on_the_page_and_never_the_customer():
    for n, i in enumerate(BATCH):
        text = squash(visible(i, n))
        assert all(squash(name) in text for name in i["vendor"]["also"]), (n, i["vendor"]["also"])
        assert squash(i["customer"]["name"]) not in map(squash, i["vendor"]["also"])


def test_some_vendors_are_named_only_in_a_logo_or_a_footer():
    for where, low, high in (("logo", 0.04, 0.2), ("foot", 0.02, 0.12)):
        chosen = [n for n, i in enumerate(BATCH) if i["vendor"]["where"] == where]
        assert low < len(chosen) / len(BATCH) < high
        assert all(squash(visible(BATCH[n], n)).count(squash(BATCH[n]["vendor"]["name"])) == 1 for n in chosen)


def test_text_length_spreads_as_widely_as_on_real_invoices():
    sizes = sorted(len(re.sub(r"\s+", " ", visible(i, n))) for n, i in enumerate(BATCH))
    assert sizes[len(sizes) // 10] < 750
    assert 1000 < sizes[len(sizes) // 2] < 1900
    assert sizes[int(len(sizes) * 0.95)] > 6000
    assert 15000 < sizes[-1] < 30000


def test_some_pages_use_small_print():
    sizes = [float(re.search(r"font:([\d.]+)pt", page_html(i, random.Random(n))).group(1)) for n, i in enumerate(BATCH)]
    assert 0.2 < sum(size <= 8 for size in sizes) / len(sizes) < 0.55
    assert min(sizes) >= 6.5


def test_a_utility_bill_never_repeats_a_charge():
    for i in BATCH:
        if i["kind"] == "utility":
            assert len({line["text"] for line in i["lines"]}) == len(i["lines"])


def test_other_amounts_on_the_page_are_marked_as_not_part_of_this_invoice():
    pages = [visible(i, n) for n, i in enumerate(BATCH)]
    crowded = [page for page in pages if "not included" in page.lower()]
    assert 0.06 < len(crowded) / len(pages) < 0.3


def test_station_names_cannot_be_real_call_signs():
    calls = [i["vendor"]["call"] for i in BATCH if i["kind"] == "tv"]
    assert calls and all(len(call) == 5 for call in calls)


def test_a_station_owner_printed_on_the_page_is_also_a_fair_vendor():
    owned = [i for i in BATCH if i["kind"] == "tv" and i["vendor"]["parent"]]
    assert owned and all(i["vendor"]["parent"] in i["labels"]["vendor_also"] for i in owned)


def test_the_ad_agency_is_on_tv_invoices_but_is_never_a_fair_vendor():
    tv = [(n, i) for n, i in enumerate(BATCH) if i["kind"] == "tv"]
    assert len({i["agency"] for _, i in tv}) > 0.6 * len(tv)
    for n, i in tv:
        assert i["agency"] in visible(i, n)
        assert squash(i["agency"]) not in map(squash, [i["vendor"]["name"]] + i["labels"]["vendor_also"])
    first = [visible(i, n).index(i["agency"]) < visible(i, n).index("Main: ") for n, i in tv]
    assert 0.15 < sum(first) / len(first) < 0.6


def test_a_few_invoices_have_handwritten_amounts():
    written = [n for n, i in enumerate(BATCH) if i["handwritten"]]
    assert 0.03 < len(written) / len(BATCH) < 0.12
    assert all("/*handwritten*/" in page_html(BATCH[n], random.Random(n)) for n in written)
    assert all("/*handwritten*/tr:not(.bar)>td.n," in page_html(BATCH[n], random.Random(n)) for n in written)  # never printed headings or dark bars


def test_most_single_totals_are_called_a_total():
    single = [i["words"]["one_total"] for i in BATCH if not i["adjustments"]]
    assert 0.6 < sum("total" in w.lower() for w in single) / len(single) < 0.85


def test_most_letters_say_what_the_firm_does():
    letters = [visible(i, n) for n, i in enumerate(BATCH) if i["kind"] == "letter"]
    cue = r"LLP|PLLC|P\.A\.|Law Group|at Law|Engineer|Survey|Accountants|CPA|Management|District Services"
    assert 0.8 < sum(bool(re.search(cue, page)) for page in letters) / len(letters) < 1


def test_no_page_uses_a_font_whose_digits_ocr_misreads():
    pages = [page_html(i, random.Random(n)) for n, i in enumerate(BATCH)]
    assert not [n for n, page in enumerate(pages) if re.search("Corbel|Candara|Constantia|'Georgia'|Georgia[,;]", page)]


def test_rough_scans_are_a_small_share():
    from gen2_render import SCANS
    assert 0.08 < (SCANS["fax"] + SCANS["poor"]) / sum(SCANS.values()) < 0.15


def test_names_and_wording_do_not_lean_on_a_few_building_blocks():
    many = [make_invoice(random.Random(seed)) for seed in range(20000, 22000)]
    words = {}
    for i in many:
        for word in {w for side in ("vendor", "customer") for w in re.findall(r"[A-Za-z]{4,}", i[side]["name"].title())}:
            words[word] = words.get(word, 0) + 1
    from gen2_lists import PLACES, STREETS, SURNAMES
    assert max(words.get(name.title(), 0) for name in SURNAMES) <= 20
    assert len(set(SURNAMES)) > 700 and len(set(PLACES)) > 400 and len(set(STREETS)) > 400
    assert len({i["vendor"]["trade"] for i in many if "trade" in i["vendor"]}) >= 24
    described = {re.split(r" - | \(|, no\.", line["text"])[0] for i in many if i["kind"] in ("trade", "simple") for line in i["lines"]}
    assert len(described) >= 140


def test_faker_names_are_the_same_every_time():
    import importlib

    import gen2_lists
    before = list(gen2_lists.SURNAMES), list(gen2_lists.PLACES)
    importlib.reload(gen2_lists)
    assert before == (gen2_lists.SURNAMES, gen2_lists.PLACES)
