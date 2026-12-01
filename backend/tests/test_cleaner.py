"""Unit Tests for Text Normalization and Cleaning."""

import pytest
from app.ingestion.cleaner import TextCleaner


def test_ligature_replacement():
    """Verify typographic ligatures (fi, fl, ffi) are decomposed to ASCII."""
    raw = "The ﬁnancial certiﬁcation of the afﬂuent ofﬁcial was verified."
    cleaned = TextCleaner.clean(raw)
    assert "financial" in cleaned
    assert "certification" in cleaned
    assert "affluent" in cleaned
    assert "official" in cleaned
    assert "ﬁ" not in cleaned
    assert "ﬂ" not in cleaned


def test_dehyphenation_across_newlines():
    """Verify hyphenated line breaks are stitched into single coherent words."""
    raw = "This is a complex implemen-\ntation of an architec-\ntural pattern."
    cleaned = TextCleaner.clean(raw)
    assert "implementation" in cleaned
    assert "architectural" in cleaned
    assert "-\n" not in cleaned


def test_control_character_stripping():
    """Verify unprintable ASCII control characters are stripped while preserving newlines."""
    raw = "Clean\x00text\x07with\x0bnull\x0cand\x1fbell."
    cleaned = TextCleaner.clean(raw)
    assert cleaned == "Cleantextwithnullandbell."


def test_excessive_whitespace_coalescing():
    """Verify runaway whitespace and excessive newlines are normalized."""
    raw = "Paragraph one.   Lots    of   spaces.\n\n\n\n\nParagraph two."
    cleaned = TextCleaner.clean(raw)
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Paragraph one. Lots of spaces.\n\nParagraph two." == cleaned


def test_empty_string_handling():
    """Verify edge cases with None or empty input."""
    assert TextCleaner.clean("") == ""
