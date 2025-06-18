"""Tests for answer parsing."""
import pytest

from mmreason.eval.parser import parse_letter, parse_number, parse_yes_no


@pytest.mark.parametrize("text,expected", [
    ("The answer is A.", "A"),
    ("(C)", "C"),
    ("Answer: B", "B"),
    ("A. cat", "A"),
    ("I think it's D because...", "D"),
    ("", None),
])
def test_parse_letter(text, expected):
    assert parse_letter(text, num_options=4) == expected


def test_parse_letter_out_of_range():
    # Z is out of 4-option range
    assert parse_letter("The answer is Z.", num_options=4) is None


@pytest.mark.parametrize("text,expected", [
    ("The total is 42", 42.0),
    ("approximately 3.14", 3.14),
    ("-5", -5.0),
    ("no number here", None),
    ("first 1 then 2 then 3", 3.0),  # picks last
])
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_parse_yesno():
    assert parse_yes_no("Yes, the cat is there.") == "yes"
    assert parse_yes_no("No, it isn't.") == "no"
    assert parse_yes_no("Maybe, idk") is None


def test_parse_number_keyword_preferred():
    from mmreason.eval.parser import parse_number
    # without preference would return 1973
    text = "I see 4 cats and 3 dogs. The answer is 7. (counted in 1973)"
    assert parse_number(text) == 7.0
