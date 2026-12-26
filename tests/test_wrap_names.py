"""Training-text augmentation: a name that sits on a line of its own is wrapped onto two lines,
the way narrow header columns wrap long names on some invoice layouts. Names here are invented."""

import random

from o3dev_tree_build import wrap_name


def test_splits_the_name_line_at_a_word_boundary():
    text = "INVOICE\nCinderpath Web Studio\n12 Elm Road"
    out = wrap_name(text, "Cinderpath Web Studio", random.Random(0))
    lines = out.split("\n")
    assert lines[0] == "INVOICE" and lines[-1] == "12 Elm Road"
    assert len(lines) == 4
    assert " ".join(lines[1:3]) == "Cinderpath Web Studio"
    assert lines[1] and lines[2]


def test_every_other_line_is_unchanged():
    text = "A\nB C\nCinderpath Web Studio\nD"
    out = wrap_name(text, "Cinderpath Web Studio", random.Random(1))
    assert out.split("\n")[:2] == ["A", "B C"] and out.split("\n")[-1] == "D"


def test_single_word_name_is_left_alone():
    text = "INVOICE\nBluewren\n12 Elm Road"
    assert wrap_name(text, "Bluewren", random.Random(0)) == text


def test_name_not_on_a_line_of_its_own_is_left_alone():
    text = "From: Cinderpath Web Studio\n12 Elm Road"
    assert wrap_name(text, "Cinderpath Web Studio", random.Random(0)) == text


def test_only_the_first_whole_line_match_is_wrapped():
    text = "Cinderpath Web Studio\nmiddle\nCinderpath Web Studio"
    lines = wrap_name(text, "Cinderpath Web Studio", random.Random(0)).split("\n")
    assert len(lines) == 4 and lines[-1] == "Cinderpath Web Studio"


def test_two_word_name_always_splits_between_the_words():
    lines = wrap_name("x\nLarkspur Pine\ny", "Larkspur Pine", random.Random(3)).split("\n")
    assert lines[1:3] == ["Larkspur", "Pine"]
