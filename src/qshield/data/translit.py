"""Offset-preserving transliteration and lowercasing augmentation.

Each transform returns the new text together with an ``offset_map`` so that
character spans can be remapped exactly. ``offset_map`` has length
``len(text) + 1``; ``offset_map[i]`` is the index in the new text where the
output for source character ``i`` starts, and ``offset_map[len(text)]`` is
``len(new_text)``. A span ``(s, e)`` maps to ``(offset_map[s], offset_map[e])``.

Schemes
- ``kk_latin_2021``: Kazakh Latin alphabet (2021 standard), with Russian
  letters mapped to their usual Latin equivalents.
- ``kk_informal``: ASCII-only informal Kazakh. Letters with several common
  spellings (``ғ``, ``қ``, ``ң``, ``ж``, ``х``, ``я``, ``ю``, ``ё``) are
  picked once per call via ``rng``.
- ``ru_gost``: GOST 7.79-2000 system B for Russian letters. Hard sign ``ъ``
  and soft sign ``ь`` are dropped. ``ц`` is ``c`` everywhere.
- ``ru_informal``: informal ASCII for Russian letters, like ``kk_informal``
  (``е`` and ``э`` are both ``e``).

The ``ru_*`` schemes only touch Russian letters, and the ``kk_*`` schemes
touch Kazakh and Russian letters. Any other character passes through
unchanged. Uppercase source characters have the first character of their
output uppercased.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from qshield.data.schema import Example, Span
from qshield.text.tokenize import make_example

SCHEMES: tuple[str, ...] = ("kk_latin_2021", "kk_informal", "ru_gost", "ru_informal")

# A value is either a single replacement, or a tuple of options that is chosen
# once per transliterate call.
_Table = Mapping[str, "str | tuple[str, ...]"]

_KK_LATIN_2021: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "io", "ж": "j",
    "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts",
    "ч": "ç", "ш": "ş", "щ": "şş", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "iu",
    "я": "ia",
    "ә": "ä", "ғ": "ğ", "қ": "q", "ң": "ñ", "ө": "ö", "ұ": "ū", "ү": "ü", "һ": "h",
    "і": "ı",
}

_KK_INFORMAL: dict[str, str | tuple[str, ...]] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": ("yo", "e"),
    "ж": ("zh", "j"), "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": ("kh", "h"), "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "", "ы": "y",
    "ь": "", "э": "e", "ю": ("yu", "iu"), "я": ("ya", "ia"),
    "ә": "a", "ғ": ("g", "gh"), "қ": ("k", "q"), "ң": ("n", "ng"), "ө": "o", "ұ": "u",
    "ү": "u", "һ": "h", "і": "i",
}

_RU_GOST: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh",
    "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "c",
    "ч": "ch", "ш": "sh", "щ": "shh", "ъ": "", "ы": "y'", "ь": "", "э": "e'", "ю": "yu",
    "я": "ya",
}

_RU_LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")

_TABLES: dict[str, _Table] = {
    "kk_latin_2021": _KK_LATIN_2021,
    "kk_informal": _KK_INFORMAL,
    "ru_gost": _RU_GOST,
    "ru_informal": {ch: v for ch, v in _KK_INFORMAL.items() if ch in _RU_LETTERS},
}


def _transliterate(
    text: str, scheme: str, rng: random.Random, active: set[int] | None = None
) -> tuple[str, list[int]]:
    if scheme not in _TABLES:
        raise ValueError(f"unknown transliteration scheme {scheme!r}")
    table = _TABLES[scheme]

    # Draw one option per multi-option letter, in sorted key order, whether or
    # not the letter occurs in ``text``. The rng consumption therefore depends
    # only on the scheme, so the same seed gives the same output.
    picks: dict[str, str] = {}
    for ch in sorted(k for k, v in table.items() if isinstance(v, tuple)):
        picks[ch] = rng.choice(table[ch])  # type: ignore[arg-type]

    out: list[str] = []
    offset_map = [0] * (len(text) + 1)
    pos = 0
    for i, ch in enumerate(text):
        offset_map[i] = pos
        low = ch.lower()
        piece = ch
        if (active is None or i in active) and low in table:
            piece = picks[low] if low in picks else table[low]  # type: ignore[assignment]
            if ch != low and piece:
                piece = piece[0].upper() + piece[1:]
        out.append(piece)
        pos += len(piece)
    offset_map[len(text)] = pos
    return "".join(out), offset_map


def transliterate(text: str, scheme: str, rng: random.Random) -> tuple[str, list[int]]:
    """Transliterate ``text`` and return ``(new_text, offset_map)``."""
    return _transliterate(text, scheme, rng)


def _meta(ex: Example) -> dict[str, object]:
    return {
        "lang": ex.lang,
        "source": ex.source,
        "is_synthetic": ex.is_synthetic,
        "annotated_labels": ex.annotated_labels,
        "is_hard_negative": ex.is_hard_negative,
    }


def translit_example(
    ex: Example, scheme: str, rng: random.Random, entity_only: bool = False
) -> Example:
    """Return a transliterated copy of ``ex`` with spans remapped and tokens rebuilt.

    With ``entity_only`` only characters inside spans are transliterated. Spans
    that lose all their characters (only ``ъ`` or ``ь`` in the text) are dropped.
    """
    active: set[int] | None = None
    if entity_only:
        active = set()
        for sp in ex.spans:
            active.update(range(sp.start, sp.end))
    new_text, m = _transliterate(ex.text, scheme, rng, active)
    spans = [
        Span(m[sp.start], m[sp.end], sp.label)
        for sp in ex.spans
        if m[sp.end] > m[sp.start]
    ]
    suffix = f"#tl-{scheme}{'-ent' if entity_only else ''}"
    return make_example(
        new_text,
        spans,
        id=ex.id + suffix,
        script="mixed" if entity_only else "latn",
        is_augmented=True,
        **_meta(ex),
    )


def lowercase_example(ex: Example) -> Example:
    """Return a lowercased copy of ``ex``. Spans are unchanged.

    Lowercasing is done per character. A character whose lowercase form is
    more than one code point (for example ``İ``) is kept as is, so the text
    length never changes and spans stay valid.
    """
    new_text = "".join(c.lower() if len(c.lower()) == 1 else c for c in ex.text)
    return make_example(
        new_text,
        ex.spans,
        id=ex.id + "#lc",
        script=ex.script,
        is_augmented=True,
        **_meta(ex),
    )
