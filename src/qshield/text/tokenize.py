"""Pre-tokeniser and conversion between character spans and BIO tags.

Tokens are Unicode letter/mark runs, digit runs, or any single other
non-space character. Text is never normalised, so offsets always index the
original string.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from qshield.data.schema import Example, Span

_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]|_", re.UNICODE)


class SpanAlignmentError(ValueError):
    """A span boundary does not fall on a token boundary, or spans overlap."""


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def pretokenize(text: str) -> list[Token]:
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def spans_to_bio(tokens: Sequence[Token], spans: Iterable[Span]) -> list[str]:
    tags = ["O"] * len(tokens)
    start_index = {t.start: i for i, t in enumerate(tokens)}
    end_index = {t.end: i for i, t in enumerate(tokens)}
    for sp in spans:
        if sp.start not in start_index or sp.end not in end_index:
            raise SpanAlignmentError(
                f"span [{sp.start}, {sp.end}) {sp.label!r} does not align to token boundaries"
            )
        first, last = start_index[sp.start], end_index[sp.end]
        if last < first:
            raise SpanAlignmentError(f"empty or inverted span [{sp.start}, {sp.end}) {sp.label!r}")
        for j in range(first, last + 1):
            if tags[j] != "O":
                raise SpanAlignmentError(
                    f"span [{sp.start}, {sp.end}) {sp.label!r} overlaps another span"
                )
            tags[j] = ("B-" if j == first else "I-") + sp.label
    return tags


def bio_to_spans(tokens: Sequence[Token], tags: Sequence[str]) -> list[Span]:
    if len(tokens) != len(tags):
        raise ValueError(f"{len(tokens)} tokens but {len(tags)} tags")
    spans: list[Span] = []
    current_label: str | None = None
    current_first: Token | None = None
    current_last: Token | None = None

    def flush() -> None:
        if current_label is not None and current_first is not None and current_last is not None:
            spans.append(Span(current_first.start, current_last.end, current_label))

    for tok, tag in zip(tokens, tags):
        if tag == "O":
            flush()
            current_label = current_first = current_last = None
            continue
        prefix, _, label = tag.partition("-")
        # An I- tag continues the open span only if it has the same label;
        # otherwise (including an orphan I- tag) it starts a new span.
        if prefix == "I" and current_label == label:
            current_last = tok
        else:
            flush()
            current_label, current_first, current_last = label, tok, tok
    flush()
    return spans


def make_example(text: str, spans: Iterable[Span], **meta: Any) -> Example:
    tokens = pretokenize(text)
    span_list = sorted(spans, key=lambda sp: (sp.start, sp.end, sp.label))
    tags = spans_to_bio(tokens, span_list)
    return Example(
        text=text,
        tokens=[t.text for t in tokens],
        token_offsets=[(t.start, t.end) for t in tokens],
        tags=tags,
        spans=span_list,
        **meta,
    )
