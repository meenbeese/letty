from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[\W_]+", flags=re.UNICODE)


def normalize_title(value: str) -> str:
    """Casefold, strip combining marks, unify '&', and drop punctuation/whitespace noise.

    Unicode letters (e.g. CJK) are preserved. Examples:
    "Léon: The Professional" -> "leon the professional"
    "Fast & Furious" -> "fast and furious"
    "Spider-Man" and "Spider Man" -> "spider man"
    """
    text = unicodedata.normalize("NFKD", value)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold().replace("&", " and ")
    text = _NON_WORD.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()
