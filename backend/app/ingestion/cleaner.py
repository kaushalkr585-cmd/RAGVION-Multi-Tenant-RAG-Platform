"""Text Normalization and Sanitization Module.

Prepares raw extracted document text for chunking and embedding generation by eliminating
encoding quirks, broken ligatures, de-hyphenating line breaks, and normalizing Unicode.
"""

import re
import unicodedata


class TextCleaner:
    """Provides stateless, deterministic text cleaning and normalization routines."""

    # Common typographical ligatures to decomposed ASCII equivalents
    LIGATURE_MAP = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
        "\u2018": "'",  # Left single quotation mark
        "\u2019": "'",  # Right single quotation mark
        "\u201c": '"',  # Left double quotation mark
        "\u201d": '"',  # Right double quotation mark
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u00a0": " ",  # Non-breaking space
        "\u00ad": "",   # Soft hyphen
        "\ufeff": "",   # UTF BOM
        "\u200b": "",   # Zero-width space
        "\u200c": "",   # Zero-width non-joiner
        "\u200d": "",   # Zero-width joiner
        "\u2060": "",   # Word joiner
        "\ufffd": "",   # Unicode replacement character
        "\uf0b7": "- ", # PDF Symbol/Wingdings bullet glyph
        "\uf0a7": "- ", # PDF Wingdings square bullet
        "\uf0d8": "- ", # PDF Wingdings arrow bullet
        "\uf0fc": "- ", # PDF Wingdings check bullet
        "\uf0a8": "- ", # PDF Wingdings diamond bullet
        "\uf020": " ",  # PDF Wingdings space glyph
    }

    # Matches a word broken across lines with a trailing hyphen: e.g. "compon-\nent"
    DEHYPHEN_PATTERN = re.compile(r"(\w+)-\s*\n\s*(\w+)", flags=re.UNICODE)

    # Matches non-printable control characters, preserving \n, \r, and \t
    CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    # Matches PDF Private Use Area glyphs and lone UTF-16 surrogates that render as tofu boxes
    CORRUPT_GLYPH_PATTERN = re.compile(r"[\ue000-\uf8ff\ud800-\udfff]")

    # Matches typographic Unicode spaces (en/em/thin/narrow spaces)
    UNICODE_SPACE_PATTERN = re.compile(r"[\u2000-\u200a\u202f\u205f\u3000]")

    # Matches 3 or more consecutive newlines
    EXCESSIVE_NEWLINES_PATTERN = re.compile(r"\n{3,}")

    # Matches multiple horizontal spaces (excluding newlines)
    EXCESSIVE_SPACES_PATTERN = re.compile(r"[^\S\r\n]{2,}")

    @classmethod
    def clean(cls, text: str) -> str:
        """Execute full cleaning and normalization pipeline on input text.
        
        Args:
            text: Raw string extracted from document.
            
        Returns:
            Sanitized, normalized string ready for chunking.
        """
        if not text:
            return ""

        # Step 1: Remove lone UTF-16 surrogates and replacement characters early
        cleaned = cls.CORRUPT_GLYPH_PATTERN.sub("", text)

        # Step 2: Normalize Unicode representation to Compatibility Decomposition + Canonical Composition (NFKC)
        # Converts full-width characters, non-standard symbols, and composite glyphs
        cleaned = unicodedata.normalize("NFKC", cleaned)

        # Step 3: Replace common ligatures, PDF symbol bullets, and non-standard punctuation
        for ligature, replacement in cls.LIGATURE_MAP.items():
            cleaned = cleaned.replace(ligature, replacement)

        # Step 4: Normalize exotic Unicode spaces to standard ASCII spaces
        cleaned = cls.UNICODE_SPACE_PATTERN.sub(" ", cleaned)

        # Step 5: De-hyphenate words broken by line wraps (e.g. "informa-\ntion" -> "information")
        cleaned = cls.DEHYPHEN_PATTERN.sub(r"\1\2", cleaned)

        # Step 6: Strip unprintable ASCII control characters (null bytes, bell, form feeds)
        cleaned = cls.CONTROL_CHAR_PATTERN.sub("", cleaned)

        # Step 7: Normalize horizontal whitespace (tabs/multiple spaces to single space)
        cleaned = cls.EXCESSIVE_SPACES_PATTERN.sub(" ", cleaned)

        # Step 8: Coalesce excessive vertical whitespace (3+ newlines -> 2 newlines)
        cleaned = cls.EXCESSIVE_NEWLINES_PATTERN.sub("\n\n", cleaned)

        # Step 9: Strip leading and trailing whitespace from each line while preserving paragraph structure
        lines = [line.strip() for line in cleaned.splitlines()]
        cleaned = "\n".join(lines).strip()

        return cleaned
