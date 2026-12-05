"""KazNERD loader over ``raw_dir/<split>.txt`` (CoNLL-style "token TAG" lines, IOB2)."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import Path

from qshield.data.schema import Example, Span
from qshield.data.sources.common import (
    LoadStats,
    detokenize,
    read_column_sentences,
    tagged_tokens_to_example,
)

# KazNERD classes not listed here (EVENT, LAW, LOCATION, ...) map to O.
KAZNERD_MAP: dict[str, str | None] = {
    "PERSON": "PERSON",
    "ORGANISATION": "ORG",
    "MONEY": "FINANCIAL_FIGURE",
    "DATE": "DATE",
    "CONTACT": "NUM_ID",  # kept only when it has enough digits, see _prefilter_tags
    "GPE": None,
    "PROJECT": None,
}

_MIN_CONTACT_DIGITS = 7
_BARE_YEAR_RE = re.compile(r"\d{4}(\s*(ж\.?|жыл\w*|г\.?|год\w*))?")


def drop_bare_years(text: str, spans: list[Span]) -> list[Span]:
    """Remove DATE spans that are only a bare year such as ``2019`` or ``2019 жылы``."""
    return [
        sp
        for sp in spans
        if not (
            sp.label == "DATE"
            and _BARE_YEAR_RE.fullmatch(text[sp.start : sp.end].strip())
        )
    ]


def _entities(tags: list[str]) -> list[tuple[str, int, int]]:
    """Group BIO tags into ``(source label, first index, last index)`` entities."""
    entities: list[tuple[str, int, int]] = []
    cur_label: str | None = None
    for i, tag in enumerate(tags):
        if tag == "O":
            cur_label = None
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "I" and cur_label == label:
            label, first, _ = entities[-1]
            entities[-1] = (label, first, i)
        else:
            cur_label = label
            entities.append((label, i, i))
    return entities


def _prefilter_tags(tokens: list[str], tags: list[str]) -> list[str]:
    """Turn CONTACT entities with fewer than 7 digits and bare-year DATE entities into O."""
    text, offsets = detokenize(tokens)
    out = list(tags)
    for label, first, last in _entities(tags):
        start, end = offsets[first][0], offsets[last][1]
        drop = False
        if label == "CONTACT":
            drop = sum(ch.isdigit() for ch in text[start:end]) < _MIN_CONTACT_DIGITS
        elif label == "DATE":
            drop = drop_bare_years(text, [Span(start, end, "DATE")]) == []
        if drop:
            out[first : last + 1] = ["O"] * (last - first + 1)
    return out


def load_kaznerd(
    raw_dir: str | Path, split: str, *, stats: LoadStats | None = None
) -> Iterator[Example]:
    path = Path(raw_dir) / f"{split}.txt"
    mapping: Mapping[str, str | None] = KAZNERD_MAP
    for index, (tokens, tags) in enumerate(read_column_sentences(path, sep=None)):
        ex = tagged_tokens_to_example(
            tokens,
            _prefilter_tags(tokens, tags),
            mapping,
            source="kaznerd",
            lang="kk",
            script="cyrl",
            id=f"kaznerd-{split}-{index}",
        )
        if ex is None:
            if stats is not None:
                stats.skipped += 1
            continue
        if stats is not None:
            stats.kept += 1
        yield ex
