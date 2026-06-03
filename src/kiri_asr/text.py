"""Khmer text normalisation.

This is the same normalisation the model was trained with.
"""
import re
import unicodedata

# Zero-width / invisible format characters. U+200B is very common in Khmer text.
_ZERO_WIDTH = dict.fromkeys(
    [0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD], None
)
_SPACE_RE = re.compile(r"\s+")


def _is_punct_or_symbol(ch: str) -> bool:
    # P* = punctuation (includes Khmer ។ ៕ ៖), S* = symbols. The spoken
    # repetition sign U+17D7 is a letter (Lm) and is therefore kept.
    return unicodedata.category(ch)[0] in ("P", "S")


def normalize_text(text: str) -> str:
    """NFC -> drop zero-width chars -> punctuation/symbols to space ->
    lower-case (only affects Latin) -> collapse whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZERO_WIDTH)
    text = "".join(" " if _is_punct_or_symbol(c) else c for c in text)
    text = text.lower()
    return _SPACE_RE.sub(" ", text).strip()
