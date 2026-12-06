"""Per-token feature dicts for the linear-chain models (spec 6.1).

``sentence_features`` returns one dict per token. A token's own features are plain keys. Its neighbours within
a ±2 window contribute prefixed keys such as ``-1:lower``, with the subset ``WINDOW_KEYS``. The first and last
tokens carry ``BOS`` and ``EOS``. Flags are present only when true.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from qshield.text.script import detect_script

NAME_FILES: tuple[str, ...] = ("en_first", "kk_first_f", "kk_first_m", "ru_first_f", "ru_first_m")
SURNAME_FILES: tuple[str, ...] = ("en_surname", "kk_surname", "ru_surname")

# Lower-cased legal-form tokens: ТОО, АО, ИП (Kazakh and Russian) and LLP, LLC, JSC.
ORG_SUFFIXES: frozenset[str] = frozenset({"тоо", "ао", "ип", "llp", "llc", "jsc"})
# Lower-cased street-type words: көше, даңғыл, улица, проспект, street and similar.
STREET_MARKERS: frozenset[str] = frozenset({
    "көше", "көшесі", "көшесінде", "көш", "даңғыл", "даңғылы", "улица", "ул", "проспект", "просп", "пр",
    "street", "st", "avenue", "ave",
})

WINDOW: tuple[int, ...] = (-2, -1, 1, 2)
WINDOW_KEYS: tuple[str, ...] = ("lower", "shape", "script", "in_first_names", "in_surnames", "org_suffix",
                                "street_marker")
MAX_AFFIX = 4
MAX_RUN = 4


@dataclass(frozen=True)
class Gazetteers:
    """Lower-cased first names and surnames read from ``resources/names``."""

    first_names: frozenset[str]
    surnames: frozenset[str]

    @classmethod
    def load(cls, resources_dir: str | Path) -> Gazetteers:
        names = Path(resources_dir) / "names"
        return cls(
            first_names=_read_words(names, NAME_FILES),
            surnames=_read_words(names, SURNAME_FILES),
        )


def _read_words(directory: Path, stems: Sequence[str]) -> frozenset[str]:
    words: set[str] = set()
    for stem in stems:
        for line in (directory / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            word = line.strip().lower()
            if word:
                words.add(word)
    return frozenset(words)


def shape(token: str) -> str:
    """Map letters to ``X``/``x``, digits to ``d``, and keep other characters. Each run of one class is capped at
    ``MAX_RUN`` characters, so ``Иван`` gives ``Xxxx`` and an 11-digit number gives ``dddd``."""
    out: list[str] = []
    run_char, run_len = "", 0
    for ch in token:
        if ch.isupper():
            mapped = "X"
        elif ch.islower():
            mapped = "x"
        elif ch.isdigit():
            mapped = "d"
        else:
            mapped = ch
        if mapped == run_char:
            run_len += 1
        else:
            run_char, run_len = mapped, 1
        if run_len <= MAX_RUN:
            out.append(mapped)
    return "".join(out)


def length_bucket(token: str) -> str:
    n = len(token)
    if n <= 4:
        return str(n)
    if n <= 8:
        return "5-8"
    return "9+"


def _own_features(token: str, gaz: Gazetteers) -> dict[str, object]:
    lower = token.lower()
    feats: dict[str, object] = {
        "lower": lower,
        "shape": shape(token),
        "script": detect_script(token),
        "len": length_bucket(token),
    }
    for k in range(1, MAX_AFFIX + 1):
        feats[f"pre{k}"] = lower[:k]
        feats[f"suf{k}"] = lower[-k:]
    if lower in gaz.first_names:
        feats["in_first_names"] = True
    if lower in gaz.surnames:
        feats["in_surnames"] = True
    if lower in ORG_SUFFIXES:
        feats["org_suffix"] = True
    if lower in STREET_MARKERS:
        feats["street_marker"] = True
    return feats


def sentence_features(tokens: list[str], gaz: Gazetteers) -> list[dict[str, object]]:
    """One feature dict per token, with ±2 window features. An empty token list gives ``[]``."""
    own = [_own_features(token, gaz) for token in tokens]
    n = len(tokens)
    out: list[dict[str, object]] = []
    for i in range(n):
        feats = dict(own[i])
        if i == 0:
            feats["BOS"] = True
        if i == n - 1:
            feats["EOS"] = True
        for offset in WINDOW:
            j = i + offset
            if not 0 <= j < n:
                continue
            prefix = f"{offset:+d}:"
            for key in WINDOW_KEYS:
                if key in own[j]:
                    feats[prefix + key] = own[j][key]
        out.append(feats)
    return out
