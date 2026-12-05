"""Script detection: decides whether text is Cyrillic, Latin or mixed."""

from __future__ import annotations

import unicodedata

MIXED_MINORITY_SHARE = 0.2


def detect_script(text: str) -> str:
    """Return "cyrl", "latn" or "mixed" from the share of Cyrillic and Latin letters.

    Text whose minority script makes up at least 20% of its letters is "mixed". Text with no
    letters is "latn".
    """
    cyrl = latn = 0
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "CYRILLIC" in name:
            cyrl += 1
        elif "LATIN" in name:
            latn += 1
    total = cyrl + latn
    if total == 0:
        return "latn"
    if min(cyrl, latn) / total >= MIXED_MINORITY_SHARE:
        return "mixed"
    return "cyrl" if cyrl > latn else "latn"
