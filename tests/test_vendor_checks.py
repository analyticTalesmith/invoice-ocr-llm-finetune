"""Behaviour of the geometry and layout helpers behind the unlabelled-vendor checks.
All names and boxes here are invented."""

from vendor_checks import Box, layout_verdict, locate_name, position_verdict


def _w(text, left, top, right=None, bottom=None):
    return (text, Box(left, top, right if right is not None else left + 0.05,
                      bottom if bottom is not None else top + 0.01))


def test_locate_name_finds_consecutive_words_and_returns_their_box():
    words = [_w("Invoice", 0.6, 0.05), _w("Brightwell", 0.1, 0.10), _w("Paper", 0.16, 0.10),
             _w("Co.", 0.22, 0.10), _w("12", 0.1, 0.12)]
    box = locate_name("Brightwell Paper Co", words)
    assert box == Box(0.1, 0.10, 0.27, 0.11)


def test_locate_name_ignores_case_and_punctuation_and_misses_absent_names():
    words = [_w("BRIGHTWELL,", 0.1, 0.1), _w("paper", 0.16, 0.1)]
    assert locate_name("Brightwell Paper", words) is not None
    assert locate_name("Northgate Mills", words) is None


def test_name_just_above_an_address_block_is_next_to_it():
    name = Box(0.10, 0.10, 0.30, 0.11)
    vendor_address = [Box(0.10, 0.115, 0.32, 0.16)]
    customer_address = [Box(0.60, 0.30, 0.85, 0.35)]
    assert position_verdict(name, vendor_address, customer_address) == "next_to_vendor_address"


def test_name_above_the_customer_address_is_reported_as_such():
    name = Box(0.60, 0.27, 0.80, 0.28)
    assert position_verdict(name, [Box(0.1, 0.1, 0.3, 0.15)], [Box(0.60, 0.285, 0.85, 0.33)]) \
        == "next_to_customer_address"


def test_name_far_from_any_address_is_neither_and_no_addresses_is_said_so():
    name = Box(0.40, 0.80, 0.60, 0.81)
    assert position_verdict(name, [Box(0.1, 0.1, 0.3, 0.15)], []) == "away_from_addresses"
    assert position_verdict(name, [], []) == "no_address_annotated"


def test_layout_verdict_compares_the_name_with_other_documents_of_the_layout():
    assert layout_verdict("brightwell paper", []) == "only_document_in_layout"
    assert layout_verdict("brightwell paper", [{"brightwell paper"}, set()]) == "same_name_labelled_elsewhere"
    assert layout_verdict("brightwell paper", [set(), set()]) == "layout_never_labels_vendor"
    assert layout_verdict("brightwell paper", [{"northgate mills"}, set()]) == "layout_labels_other_vendor"
