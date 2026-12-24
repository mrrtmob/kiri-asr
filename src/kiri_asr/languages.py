"""The languages a set of model folders can hold.

A models folder has one folder per language, each laid out like any Kiri ASR model
(encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt, and the .int8.onnx files):

    models/km   models/en   models/zh   models/vn
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_LANGUAGE = "km"
# code -> (name, other names accepted for it, also as the folder's name)
LANGUAGES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "km": ("Khmer", ("kh", "khmer")),
    "en": ("English", ("english",)),
    "zh": ("Chinese", ("cn", "chinese")),
    "vi": ("Vietnamese", ("vn", "vietnamese")),
}


def language_code(name: str) -> str:
    """"vn", "Vietnamese" or "vi" -> "vi". Raises ValueError for a language that is not known."""
    n = str(name).strip().lower()
    for code, (_, others) in LANGUAGES.items():
        if n == code or n in others:
            return code
    raise ValueError(f"Unknown language {name!r}; choose one of "
                     + ", ".join(f"{c} ({v[0]})" for c, v in LANGUAGES.items()))


def language_folders(root) -> Dict[str, Path]:
    """The languages found in a models folder: {code: model folder}."""
    root, found = Path(root), {}
    for code, (_, others) in LANGUAGES.items():
        for name in (code, *others):
            if (root / name / "tokens.txt").is_file():
                found[code] = root / name
                break
    return found


def pick_language(root, language: Optional[str] = None) -> Tuple[str, Path]:
    """(code, folder) of one language in a models folder; without a language, Khmer if it is there."""
    found = language_folders(root)
    if not found:
        raise FileNotFoundError(f"No model in {root} (expected tokens.txt, or language folders such as km, en, zh, vn)")
    if language is None:
        code = DEFAULT_LANGUAGE if DEFAULT_LANGUAGE in found else next(iter(found))
    else:
        code = language_code(language)
        if code not in found:
            raise FileNotFoundError(f"No {LANGUAGES[code][0]} model in {root} (found: {', '.join(found)})")
    return code, found[code]
