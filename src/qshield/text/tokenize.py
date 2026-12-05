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


def _span_token_range(tokens: Sequence[Token], sp: Span) -> tuple[int, int]:
    """Return the inclusive token index range covered by ``sp``.

    Whitespace at either span edge is trimmed. Every non-whitespace character
    belongs to a token, so any gap between tokens is whitespace. A boundary
    strictly inside a token, or a span with no tokens in it, raises.
    """
    first = next((i for i, t in enumerate(tokens) if t.end > sp.start), None)
    last = next((i for i in range(len(tokens) - 1, -1, -1) if tokens[i].start < sp.end), None)
    if first is None or last is None or last < first:
        raise SpanAlignmentError(
            f"span [{sp.start}, {sp.end}) {sp.label!r} is empty or contains only whitespace"
        )
    if tokens[first].start < sp.start:
        raise SpanAlignmentError(
            f"span start {sp.start} {sp.label!r} falls inside token {tokens[first].text!r}"
        )
    if tokens[last].end > sp.end:
        raise SpanAlignmentError(
            f"span end {sp.end} {sp.label!r} falls inside token {tokens[last].text!r}"
        )
    return first, last


def spans_to_bio(tokens: Sequence[Token], spans: Iterable[Span]) -> list[str]:
    """Convert character spans to BIO tags over ``tokens``.

    Whitespace at span edges is trimmed before alignment. Raises
    ``SpanAlignmentError`` if a boundary falls inside a token, a span contains
    no tokens, or two spans overlap. Callers that process many examples must
    catch ``SpanAlignmentError`` per example.
    """
    tags = ["O"] * len(tokens)
    for sp in spans:
        first, last = _span_token_range(tokens, sp)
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
    # Store the canonical spans (trimmed to token edges) so that spans and tags
    # always agree, whatever whitespace the caller's offsets included.
    canonical = bio_to_spans(tokens, tags)
    return Example(
        text=text,
        tokens=[t.text for t in tokens],
        token_offsets=[(t.start, t.end) for t in tokens],
        tags=tags,
        spans=canonical,
        **meta,
    )
