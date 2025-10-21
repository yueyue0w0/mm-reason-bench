"""Answer parsing.

VLM outputs are messy. We need robust regex-based extraction
for multiple-choice and numeric answers.
"""
from __future__ import annotations

import re
from typing import Optional


_LETTER_PATTERNS = [
    re.compile(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Z])\)?", re.I),
    re.compile(r"^\s*\(?([A-Z])\)?[\.\s)]"),
    re.compile(r"\(([A-Z])\)"),
    re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])"),
]

_NUM_PATTERN = re.compile(r"-?\d+\.?\d*")


def parse_letter(text: str, num_options: int = 4) -> Optional[str]:
    """Extract a letter A-? from raw output."""
    if not text:
        return None
    # normalize fancy quotes
    text = text.replace("“", '"').replace("”", '"')\
                .replace("‘", "'").replace("’", "'")
    valid = {chr(65 + i) for i in range(num_options)}
    for pat in _LETTER_PATTERNS:
        for m in pat.finditer(text):
            letter = m.group(1).upper()
            if letter in valid:
                return letter
    return None


def parse_number(text: str) -> Optional[float]:
    """Pull the last number out of raw text — common for math questions."""
    if not text:
        return None
    matches = _NUM_PATTERN.findall(text)
    if not matches:
        return None
    # prefer numbers near "answer" / "total" if the keyword is present
    for kw in ("answer is", "total is", "total of", "are", "there is", "there are"):
        idx = text.lower().find(kw)
        if idx >= 0:
            tail = text[idx + len(kw):]
            tail_matches = _NUM_PATTERN.findall(tail)
            if tail_matches:
                try:
                    return float(tail_matches[0])
                except ValueError:
                    pass
    try:
        return float(matches[-1])
    except ValueError:
        return None


def parse_yes_no(text: str) -> Optional[str]:
    if not text:
        return None
    t = text.strip().lower()
    # check the first 30 chars — model sometimes leads with the answer
    head = t[:30]
    if re.search(r"\byes\b", head) or re.search(r"\btrue\b", head):
        return "yes"
    if re.search(r"\bno\b", head) or re.search(r"\bfalse\b", head):
        return "no"
    return None


def parse_choice_text(text: str, choices: list[str]) -> Optional[str]:
    """If model echoes the choice text, find which one."""
    if not text or not choices:
        return None
    t = text.strip().lower()
    best = None
    best_len = 0
    for i, c in enumerate(choices):
        cl = c.strip().lower()
        if cl and cl in t and len(cl) > best_len:
            best = chr(65 + i)
            best_len = len(cl)
    return best
