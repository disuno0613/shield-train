"""NEREL loader over ``raw_dir/<dir>/<doc>.txt`` with brat ``<doc>.ann`` annotations.

Offsets index the ``.txt`` file as-is, so the file is read with ``newline=""``
to keep CRLF characters. Each document is split into sentences and every
sentence becomes one Example.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from qshield.data.schema import Example, Span
from qshield.data.sources.common import LoadStats
from qshield.data.sources.kaznerd import drop_bare_years
from qshield.labels import SOURCE_ANNOTATED
from qshield.text.tokenize import SpanAlignmentError, make_example

NEREL_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "ORGANIZATION": "ORG",
    "MONEY": "FINANCIAL_FIGURE",
    "DATE": "DATE",
}

# Split name -> directory name. NEREL ships its dev split as "dev".
_SPLIT_DIRS: dict[str, str] = {"train": "train", "validation": "dev", "test": "test"}

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ])")


def _parse_ann(path: Path) -> list[Span]:
    """Read mapped continuous text-bound annotations ("T" lines) from a brat file."""
    spans: list[Span] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("T"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            label, _, offsets = parts[1].partition(" ")
            # Discontinuous spans ("s e;s e") and unmapped types are not used.
            if label not in NEREL_MAP or ";" in offsets:
                continue
            start, end = offsets.split(" ")
            spans.append(Span(int(start), int(end), NEREL_MAP[label]))
    return spans


def _flatten(spans: list[Span]) -> list[Span]:
    """Keep non-overlapping spans, preferring the longer one (outermost when nested)."""
    kept: list[Span] = []
    for sp in sorted(spans, key=lambda s: (-(s.end - s.start), s.start, s.label)):
        if all(sp.end <= k.start or k.end <= sp.start for k in kept):
            kept.append(sp)
    return sorted(kept, key=lambda s: (s.start, s.end))


def _sentence_bounds(text: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_BREAK.finditer(text):
        bounds.append((start, m.start()))
        start = m.end()
    bounds.append((start, len(text)))
    return [(s, e) for s, e in bounds if text[s:e].strip()]


def load_nerel(
    raw_dir: str | Path, split: str, *, stats: LoadStats | None = None
) -> Iterator[Example]:
    if split not in _SPLIT_DIRS:
        raise ValueError(f"unknown NEREL split {split!r}")
    base = Path(raw_dir) / _SPLIT_DIRS[split]
    for doc in sorted(base.glob("*.txt")):
        with doc.open("r", encoding="utf-8", newline="") as f:
            text = f.read()
        spans = _parse_ann(doc.with_suffix(".ann"))
        for index, (start, end) in enumerate(_sentence_bounds(text)):
            sent_text = text[start:end]
            # Spans crossing a sentence boundary are dropped before flattening, so a
            # crossing span cannot suppress a valid in-sentence span.
            sent_spans = [
                Span(sp.start - start, sp.end - start, sp.label)
                for sp in spans
                if sp.start >= start and sp.end <= end
            ]
            sent_spans = _flatten(drop_bare_years(sent_text, sent_spans))
            try:
                ex = make_example(
                    sent_text,
                    sent_spans,
                    id=f"nerel-{split}-{doc.stem}-{index}",
                    source="nerel",
                    lang="ru",
                    script="cyrl",
                    is_synthetic=False,
                    is_augmented=False,
                    annotated_labels=SOURCE_ANNOTATED["nerel"],
                )
            except SpanAlignmentError:
                if stats is not None:
                    stats.skipped += 1
                continue
            if stats is not None:
                stats.kept += 1
            yield ex
